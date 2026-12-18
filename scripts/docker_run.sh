#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-osnabotics_hack_ws:lyrical}"

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "Image ${IMAGE} does not exist. Building it with Docker Compose..."
  cd "${ROOT_DIR}"
  docker compose build
fi

SSH_ARGS=()
if [ -n "${SSH_AUTH_SOCK:-}" ]; then
  SSH_ARGS=(
    -v "${SSH_AUTH_SOCK}:/ssh-agent"
    -e SSH_AUTH_SOCK=/ssh-agent
  )
fi

exec docker run --rm -it \
  --gpus all \
  --network host \
  --ipc host \
  -e "DISPLAY=${DISPLAY:-}" \
  -e QT_X11_NO_MITSHM=1 \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "${ROOT_DIR}:/workspaces/osnabotics_hack_ws" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  "${SSH_ARGS[@]}" \
  "${IMAGE}" \
  bash -l
