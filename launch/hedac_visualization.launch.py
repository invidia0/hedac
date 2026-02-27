from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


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

    return LaunchDescription([viz_topic_prefix_arg, fmu_prefix_arg, visualizer_node])
