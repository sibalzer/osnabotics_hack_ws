# syntax=docker/dockerfile:1

FROM nvidia/cuda:13.3.1-devel-ubuntu26.04

ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    ROS_DISTRO=lyrical \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    CUDAToolkit_ROOT=/usr/local/cuda \
    CUDA_HOME=/usr/local/cuda \
    QT_X11_NO_MITSHM=1 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/lib

SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl gnupg2 lsb-release sudo locales \
      build-essential cmake git pkg-config patchelf \
      python3 python3-pip python3-numpy python3-yaml \
      libassimp-dev libyaml-cpp-dev libomp-dev libtbb-dev \
      libeigen3-dev libjsoncpp-dev libboost-all-dev \
      libgl1-mesa-dri libegl1 libgles2 libglu1-mesa mesa-utils \
      libvulkan-dev vulkan-tools vulkan-validationlayers \
      glslang-tools spirv-tools \
      libx11-6 libxext6 libxrender1 libxcb-xinerama0 \
      libxkbcommon-x11-0 libqt5x11extras5 libnss3 libasound2t64 \
      libglfw3-dev xauth x11-apps x11-utils \
      openssh-client \
    && rm -rf /var/lib/apt/lists/*

# ROS 2 Lyrical on Ubuntu 26.04 (Resolute)
RUN curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu resolute main" \
      > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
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
      python3-rosdep \
    && rm -rf /var/lib/apt/lists/*

RUN rosdep init || true

RUN groupadd --gid "${USER_GID}" ubuntu 2>/dev/null || true \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash ubuntu 2>/dev/null || true \
    && echo "ubuntu ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/ubuntu \
    && chmod 0440 /etc/sudoers.d/ubuntu \
    && mkdir -p /workspaces/osnabotics_hack_ws \
    && chown -R "${USER_UID}:${USER_GID}" /workspaces

RUN echo "source /opt/ros/lyrical/setup.bash" >> /home/ubuntu/.bashrc

USER ubuntu
WORKDIR /workspaces/osnabotics_hack_ws

CMD ["bash", "-l"]
