import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description() -> LaunchDescription:
    viz_topic_prefix_arg = DeclareLaunchArgument(
        "viz_topic_prefix",
        default_value="hedac/debug",
        description="Base topic prefix used by HEDAC debug publishers.",
    )
    fmu_prefix_arg = DeclareLaunchArgument(
        "fmu_prefix",
        default_value="",
        description="Optional PX4 topic prefix (e.g., /uav_1).",
    )

    visualizer_node = Node(
        package="hedac_ros2",
        executable="hedac_matplotlib_visualizer",
        name="hedac_matplotlib_visualizer",
        output="screen",
        parameters=[
            {
                "viz_topic_prefix": LaunchConfiguration("viz_topic_prefix"),
                "fmu_prefix": LaunchConfiguration("fmu_prefix"),
            }
        ],
    )

    package_share = get_package_share_directory("hedac_ros2")
    default_config_path = os.path.join(package_share, "config", "hedac_px4_params.yaml")
    default_gp_server_config_path = os.path.join(
        package_share, "config", "gp_server_config.yaml"
    )

    hedac_config_arg = DeclareLaunchArgument(
        "hedac_config_path",
        default_value=default_config_path,
        description="Path to HEDAC YAML configuration file.",
    )

    launch_gp_server_arg = DeclareLaunchArgument(
        "launch_gp_server",
        default_value="false",
        description="Set to 'true' to launch the centralized GP server node.",
    )

    gp_server_config_arg = DeclareLaunchArgument(
        "gp_server_config_path",
        default_value=default_gp_server_config_path,
        description="Path to GP server YAML configuration file.",
    )

    hedac_node = Node(
        package="hedac_ros2",
        executable="hedac_px4_node",
        name="hedac_px4_node",
        output="screen",
        parameters=[LaunchConfiguration("hedac_config_path")],
    )

    gp_server_node = Node(
        package="hedac_ros2",
        executable="gp_server",
        name="hedac_gp_server",
        output="screen",
        parameters=[LaunchConfiguration("gp_server_config_path")],
        condition=IfCondition(LaunchConfiguration("launch_gp_server")),
    )

    return LaunchDescription([
        hedac_config_arg,
        launch_gp_server_arg,
        gp_server_config_arg,
        hedac_node,
        gp_server_node,
        viz_topic_prefix_arg,
        fmu_prefix_arg,
        visualizer_node,
    ])
