"""Standard racer launch entrypoint for acorn_racer_swarm.

The ``debug_viz`` launch argument (default ``false``) toggles the RViz debug
display publishers for the node (dev only). In every scored run it must stay
OFF: when OFF no debug publisher objects are created, no extra computation
runs and the drive commands are bit-identical (see package README).

The ``planner`` launch argument (default ``"arc"``) selects the local
planner: ``"arc"`` (the shipped corridor-arc planner, bit-identical to the
pre-MPPI baseline) or one of the vectorized MPPI arms (``"mppi"`` the old
reference arm, ``"mppi_fast"`` the fast arm; on their fallbacks the arc
planner takes over).  The safety state machine (sheep wait / hold / reverse
/ spin) sits on top of either planner, unchanged.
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
        DeclareLaunchArgument(
            "planner",
            default_value="mppi_fast",
            description="Local planner: 'arc' (the shipped "
                        "corridor-arc planner, the default) or 'mppi' / "
                        "'mppi_fast' (the vectorized MPPI arms; the arc "
                        "planner takes over on their fallbacks). The "
                        "safety state machine is unchanged.",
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
                # Plain string parameter ("arc" | "mppi" | "mppi_fast").
                "planner": LaunchConfiguration("planner"),
            }],
        ),
    ])
