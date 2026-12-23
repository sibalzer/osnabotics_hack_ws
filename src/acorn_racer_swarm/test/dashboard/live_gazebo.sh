#!/usr/bin/env bash
# Host-side spectator coordinator for the dashboard's live Gazebo viewer.
#
# SPECTATOR ONLY — it never starts a second simulator, never publishes
# robot/control topics and never touches the evaluator:
#
#   * watches docker for the *running* evaluation container (a fresh
#     `docker compose run --rm sim` per attempt, named acorn-eval-*)
#   * reads GZ_PARTITION / ROS_DOMAIN_ID from the ros2 launch child's
#     /proc environ inside that container (the python evaluator's own
#     environ does not carry them — only the launch subprocess does)
#   * finds the world SDF path from the newest series eval_run.log
#     ("world: /tmp/acorn_race_track/<hash>/field.sdf"; fallback: the
#     gz-sim-main cmdline inside the container) and `docker cp`s it out
#   * while an eval container exists, runs ONE extra read-only spectator
#     container (osnabotics_hack_ws:lyrical-gzlive2) on the SAME partition:
#       - Xvfb :99
#       - `gz sim -g --gui-config gazebo_follow.config /live/world/field.sdf`
#         (the GUI client joins the running world over DDS; the local world
#         file is only the fallback it needs to start)
#       - CameraTracking follows the robot via /gui/track (track_msg.txt)
#       - frame_writer.py parses ffmpeg x11grab frames into
#         live/frames/latest.jpg + state.json, which the host-side
#         live_server.py serves to the dashboard as multipart MJPEG
#   * re-attaches on every new eval container (new per-run DDS partition);
#     idles (no frames -> stream shows idle) when none is running
#
# Requires only bash + the docker CLI on the host. No ROS, no Gazebo.
#
# Build the spectator image once:
#   docker build -f <repo>/src/acorn_racer_swarm/test/dashboard/Dockerfile.gzlive2 \
#       -t osnabotics_hack_ws:lyrical-gzlive2 .
set -u

DASH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIVE_DIR="$DASH_DIR/live"
FRAMES_DIR="$LIVE_DIR/frames"
WORLD_DIR="$LIVE_DIR/world"
SPEC_NAME="acorn-gzlive2-spectator"
IMAGE="${ACORN_GZLIVE2_IMAGE:-osnabotics_hack_ws:lyrical-gzlive2}"
POLL_S="${ACORN_GZLIVE_POLL_S:-5}"

mkdir -p "$FRAMES_DIR" "$WORLD_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

cleanup() { docker rm -f "$SPEC_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM

# --- results roots (for locating the newest eval_run.log) ----------------
RESULTS_CANDIDATES=("$DASH_DIR/../results")
MAIN_ROOT="$(git -C "$DASH_DIR" worktree list --porcelain 2>/dev/null \
  | awk '/^worktree /{sub(/^worktree /,""); print; exit}')"
[ -n "$MAIN_ROOT" ] && RESULTS_CANDIDATES+=("$MAIN_ROOT/src/acorn_racer_swarm/test/results")
[ -n "${ACORN_DASH_RESULTS:-}" ] && RESULTS_CANDIDATES+=("$ACORN_DASH_RESULTS")

find_eval_container() {
  local name cmd
  while IFS=$'\t' read -r name cmd; do
    [ -n "$name" ] || continue
    case "$name" in acorn-eval-*) printf '%s\n' "$name"; return 0 ;; esac
    case "$cmd" in *evaluate_submission*) printf '%s\n' "$name"; return 0 ;; esac
  done < <(docker ps --format $'{{.Names}}\t{{.Command}}' 2>/dev/null)
  return 1
}

extract_ros_env() {
  # $1 = eval container; sets GZ_PARTITION / ROS_DOMAIN_ID (may stay empty
  # while the ros2 launch child is not up yet)
  GZ_PARTITION=""
  ROS_DOMAIN_ID=""
  local out
  out="$(docker exec "$1" sh -c '
    pids=""
    if command -v pgrep >/dev/null 2>&1; then
      pids="$(pgrep -f acorn_race_eval.launch.py 2>/dev/null || true)"
    fi
    if [ -z "$pids" ]; then
      for d in /proc/[0-9]*; do
        [ -r "$d/cmdline" ] || continue
        c="$(tr "\0" " " < "$d/cmdline" 2>/dev/null || true)"
        case "$c" in *acorn_race_eval.launch.py*) pids="$pids ${d#/proc/}" ;; esac
      done
    fi
    for p in $pids; do
      tr "\0" "\n" < "/proc/$p/environ" 2>/dev/null || true
    done' 2>/dev/null)" || true
  GZ_PARTITION="$(printf '%s\n' "$out" | grep '^GZ_PARTITION=' | tail -n1 | cut -d= -f2-)"
  ROS_DOMAIN_ID="$(printf '%s\n' "$out" | grep '^ROS_DOMAIN_ID=' | tail -n1 | cut -d= -f2-)"
}

newest_eval_log() {
  local root f newest="" newest_m=0 m
  for root in "${RESULTS_CANDIDATES[@]}"; do
    [ -d "$root" ] || continue
    while IFS= read -r f; do
      m="$(stat -c %Y "$f" 2>/dev/null || echo 0)"
      if [ "$m" -gt "$newest_m" ]; then newest_m=$m; newest=$f; fi
    done < <(find "$root" -maxdepth 4 -type f -name eval_run.log 2>/dev/null)
  done
  [ -n "$newest" ] && printf '%s\n' "$newest"
}

world_from_log() {
  local f
  f="$(newest_eval_log)" || return 1
  [ -n "$f" ] || return 1
  grep -oE 'world: /tmp/[A-Za-z0-9_/.-]+\.sdf' "$f" | tail -n1 | awk '{print $2}'
}

world_from_container() {
  docker exec "$1" sh -c '
    for d in /proc/[0-9]*; do
      [ -r "$d/cmdline" ] || continue
      c="$(tr "\0" " " < "$d/cmdline" 2>/dev/null || true)"
      case "$c" in *gz-sim-main*) printf "%s\n" "$c" ;; esac
    done' 2>/dev/null | grep -oE '/tmp/[A-Za-z0-9_/.-]+\.sdf' | head -n1
}

spectator_running() {
  docker ps -q --filter "name=^${SPEC_NAME}$" 2>/dev/null | grep -q .
}

start_spectator() {
  docker rm -f "$SPEC_NAME" >/dev/null 2>&1 || true
  log "starting spectator (GZ_PARTITION=$GZ_PARTITION ROS_DOMAIN_ID=$ROS_DOMAIN_ID)"
  docker run -d --rm --name "$SPEC_NAME" \
    --network host --ipc host \
    -e "GZ_PARTITION=$GZ_PARTITION" \
    -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" \
    -e "DISPLAY=:99" \
    -v "$LIVE_DIR:/live" \
    "$IMAGE" bash -lc '
      set -u
      pkill -f "Xvfb :99" 2>/dev/null || true
      Xvfb :99 -screen 0 1280x800x24 -nolisten tcp >/tmp/gzlive2_xvfb.log 2>&1 &
      XVFB=$!
      sleep 2
      python3 /live/frame_writer.py --out /live/frames --display :99 \
        --size 1280x800 --scale 1024x640 --fps 30 \
        >/tmp/gzlive2_writer.log 2>&1 &
      WRITER=$!
      gz sim -g -v 2 --gui-config /live/gazebo_follow.config /live/world/field.sdf \
        >/tmp/gzlive2_gui.log 2>&1 &
      GZ=$!
      # Drive CameraTracking in the GUI toward the robot. GUI-only topic;
      # retries while the GUI scene/robot finishes loading.
      for i in $(seq 1 45); do
        ros2 topic pub -1 /gui/track gz.msgs.CameraTrack "$(cat /live/track_msg.txt)" \
          >/tmp/gzlive2_track.log 2>&1 || true
        kill -0 $GZ 2>/dev/null || break
        sleep 2
      done
      wait $GZ 2>/dev/null
      kill $WRITER $XVFB 2>/dev/null || true
    '
  if [ $? -ne 0 ]; then
    log "spectator start FAILED — check image $IMAGE (docker build -f Dockerfile.gzlive2)"
  else
    log "spectator running"
  fi
}

CURRENT=""
WORLD_ATTACHED=""
ATTACH_WAITED=0
log "watching for evaluation containers (poll ${POLL_S}s)…"
while true; do
  CONTAINER="$(find_eval_container || true)"

  if [ -z "$CONTAINER" ]; then
    if [ -n "$CURRENT" ]; then
      log "no evaluation container — detaching (stream goes idle)"
      cleanup
      CURRENT=""
      WORLD_ATTACHED=""
      ATTACH_WAITED=0
      GZ_PARTITION=""
      ROS_DOMAIN_ID=""
    fi
    sleep "$POLL_S"
    continue
  fi

  if [ "$CONTAINER" != "$CURRENT" ]; then
    CURRENT="$CONTAINER"
    WORLD_ATTACHED=""
    ATTACH_WAITED=0
    cleanup   # drop the spectator bound to the previous attempt container
    log "evaluation container: $CONTAINER — attaching spectator"
    extract_ros_env "$CONTAINER"
  fi

  if [ -z "$GZ_PARTITION" ] || [ -z "$ROS_DOMAIN_ID" ]; then
    ATTACH_WAITED=$((ATTACH_WAITED + 1))
    [ "$ATTACH_WAITED" -eq 1 ] && log "waiting for the ros2 launch child (GZ_PARTITION/ROS_DOMAIN_ID not visible yet)"
    sleep "$POLL_S"
    continue
  fi

  WORLD="$(world_from_log || true)"
  [ -n "$WORLD" ] || WORLD="$(world_from_container "$CONTAINER" || true)"
  if [ -z "$WORLD" ]; then
    ATTACH_WAITED=$((ATTACH_WAITED + 1))
    [ "$ATTACH_WAITED" -eq 2 ] && log "world SDF not found yet (track not generated / log not written)"
    sleep "$POLL_S"
    continue
  fi

  if [ "$WORLD" != "$WORLD_ATTACHED" ]; then
    if docker cp "$CONTAINER:$WORLD" "$WORLD_DIR/field.sdf" 2>/dev/null; then
      echo "$WORLD" > "$LIVE_DIR/world_path"
      WORLD_ATTACHED="$WORLD"
      log "world attached: $WORLD -> $WORLD_DIR/field.sdf"
    else
      log "docker cp of $WORLD failed; retrying next poll"
      sleep "$POLL_S"
      continue
    fi
  fi

  if spectator_running; then
    : # frame_writer keeps live/frames/latest.jpg fresh inside the spectator
  else
    start_spectator
  fi

  sleep "$POLL_S"
done
