cmake_minimum_required(VERSION 3.8)
project(acorn_racer_swarm)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  scripts/racer.py
  # Stillstand hold + through-crawl supervisor (default-off flags):
  scripts/stillstand_crawl.py
  scripts/core.py
  scripts/behavior.py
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
