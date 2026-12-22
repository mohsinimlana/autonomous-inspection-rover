"""Launch file bringing up robot_state_publisher, Nav2, SLAM Toolbox, SafetyGuardNode, and AgentSupervisorNode."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    desc_share = get_package_share_directory("rover_description")
    nav_share = get_package_share_directory("rover_nav")
    urdf_file = os.path.join(desc_share, "urdf", "rover.urdf.xacro")
    nav2_params = os.path.join(nav_share, "config", "nav2_params.yaml")

    use_sim_time = LaunchConfiguration("use_sim_time")
    use_ollama = LaunchConfiguration("use_ollama")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("use_ollama", default_value="false"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{
                "use_sim_time": use_sim_time,
                "robot_description": Command(["xacro ", urdf_file]),
            }],
        ),
        Node(
            package="rover_nav",
            executable="safety_guard_node",
            parameters=[{"use_sim_time": use_sim_time}],
        ),
        Node(
            package="rover_nav",
            executable="agent_supervisor_node",
            parameters=[
                {"use_sim_time": use_sim_time, "use_ollama": use_ollama},
                nav2_params,
            ],
        ),
    ])
