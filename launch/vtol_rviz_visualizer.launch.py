import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("hedac_ros2")
    default_params = os.path.join(package_share, "config", "vtol_rviz_visualizer.yaml")

    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="map_static_tf",
        output="screen",
        arguments=[
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "1",
            "world",
            "map",
        ],
    )

    start_rviz_cmd = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=[
            "-d",
            os.path.join(package_share, "config", "vtol_rviz_visualizer.rviz"),
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to vtol_rviz_visualizer YAML parameters.",
            ),
            static_tf,
            TimerAction(period=0.5, actions=[start_rviz_cmd]),
            Node(
                package="hedac_ros2",
                executable="vtol_rviz_visualizer",
                name="vtol_rviz_visualizer",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                ],
            ),
        ]
    )
