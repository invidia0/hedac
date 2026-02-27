import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("hedac_ros2")
    default_config_path = os.path.join(package_share, "config", "hedac_px4_params.yaml")

    hedac_config_arg = DeclareLaunchArgument(
        "hedac_config_path",
        default_value=default_config_path,
        description="Path to HEDAC YAML configuration file.",
    )

    hedac_node = Node(
        package="hedac_ros2",
        executable="hedac_px4_node",
        name="hedac_px4_node",
        output="screen",
        parameters=[
            {
                "hedac_config_path": LaunchConfiguration("hedac_config_path"),
            }
        ],
    )

    return LaunchDescription([hedac_config_arg, hedac_node])
