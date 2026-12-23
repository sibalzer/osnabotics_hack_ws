"""Standard racer launch entrypoint for acorn_racer_swarm.

The ``debug_viz`` launch argument (default ``false``) toggles the RViz debug
display publishers for the node (dev only). In every scored run it must stay
OFF: when OFF no debug publisher objects are created, no extra computation
runs and the drive commands are bit-identical (see package README).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "debug_viz",
            default_value="false",
            description="Enable the /acorn_debug/* RViz visualization "
                        "(dev only; OFF in all scored runs).",
        ),
        Node(
            package="acorn_racer_swarm",
            executable="racer.py",
            name="acorn_racer_swarm",
            output="screen",
            parameters=[{
                "use_sim_time": True,
                # "false" | "true" -> Python bool for declare_parameter.
                "debug_viz": PythonExpression([
                    "'",
                    LaunchConfiguration("debug_viz"),
                    "' in ('true', 'True', '1', 'yes')",
                ]),
            }],
        ),
    ])
