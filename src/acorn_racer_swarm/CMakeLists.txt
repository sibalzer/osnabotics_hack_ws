cmake_minimum_required(VERSION 3.8)
project(acorn_racer_swarm)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  scripts/racer.py
  scripts/core.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  config
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
