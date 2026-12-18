#!/usr/bin/env bash
set -u

echo "== GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total \
    --format=csv,noheader || true
else
  echo "nvidia-smi not found"
fi

echo
echo "== CUDA =="
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -3
else
  echo "nvcc not found"
fi

echo
echo "== OptiX runtime =="
if [ -e /usr/share/nvidia/nvoptix.bin ] || ldconfig -p 2>/dev/null | grep -q libnvoptix; then
  echo "OptiX runtime found"
else
  echo "OptiX runtime not found (Embree remains available)"
fi

echo
echo "== Vulkan =="
if command -v vulkaninfo >/dev/null 2>&1; then
  vulkaninfo --summary 2>/dev/null | grep -E "GPU|deviceName|driverName|apiVersion" | head -12 || true
else
  echo "vulkaninfo not found"
fi

echo
echo "== ROS / Gazebo =="
if command -v ros2 >/dev/null 2>&1; then
  echo "ROS_DISTRO=${ROS_DISTRO:-unset}"
  ros2 pkg prefix ros_gz_sim 2>/dev/null || echo "ros_gz_sim not found"
else
  echo "ros2 not found"
fi
if command -v gz >/dev/null 2>&1; then
  gz sim --versions 2>/dev/null | head -8 || true
else
  echo "gz not found"
fi
