cmake_minimum_required(VERSION 3.8)
project(acorn_racer_swarm)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  scripts/racer.py
  scripts/core.py
  scripts/behavior.py
  scripts/frame.py
  scripts/perception.py
  scripts/planner.py
  # Direction guard (Richtungsprüfung), switch-gated, default OFF:
  # installed as an importable module next to core/behavior.
  scripts/direction_guard.py
  # Debug visualization (dev only, gated by debug_viz:=false in scored runs):
  # pure-python converter + ROS binding; installed as importable modules.
  scripts/debug_viz.py
  scripts/debug_viz_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  config
  launch
  DESTINATION share/${PROJECT_NAME}
)
# config/debug.rviz ships inside config/ for the RViz display configuration.

ament_package()
