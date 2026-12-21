"""Standard racer launch entrypoint for acorn_racer_swarm."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="acorn_racer_swarm",
            executable="racer.py",
            name="acorn_racer_swarm",
            output="screen",
            parameters=[{"use_sim_time": True}],
        ),
    ])
