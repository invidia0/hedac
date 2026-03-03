import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_instances(context) -> list[int]:
    """Resolve the PX4 instance list from launch arguments.

    Priority (highest to lowest):
    1. ``px4_instances``: explicit comma-separated list, e.g. ``"1,2,3"`` or ``"10,11"``.
    2. ``px4_instance_offset`` + ``num_robots``: offset-based shorthand,
       e.g. offset=1 + n=3  →  [1, 2, 3].
    3. ``num_robots`` alone (legacy): treated as offset=0, giving [0, 1, …, n-1].
    """
    raw_instances = LaunchConfiguration("px4_instances").perform(context).strip()
    if raw_instances:
        return sorted(int(x.strip()) for x in raw_instances.split(",") if x.strip())

    n = int(LaunchConfiguration("num_robots").perform(context))
    offset = int(LaunchConfiguration("px4_instance_offset").perform(context))
    return list(range(offset, offset + n))


def _instance_to_prefix(inst: int) -> str:
    """Convert a PX4 instance number to a ROS 2 topic prefix.

    Instance 0 → ``""``  (unprefixed, compatible with single-robot convention)
    Instance N → ``"/px4_N"``
    """
    return "" if inst == 0 else f"/px4_{inst}"


def launch_setup(context, *args, **kwargs):
    instances = _parse_instances(context)
    config_dir = LaunchConfiguration("hedac_config_dir").perform(context)
    gp_cfg = LaunchConfiguration("gp_server_config_path").perform(context)

    fmu_prefixes = [_instance_to_prefix(inst) for inst in instances]

    nodes = []
    for seq_idx, inst in enumerate(instances):
        prefix = fmu_prefixes[seq_idx]
        # Use a per-instance YAML file when it exists, otherwise fall back to index-0 defaults.
        per_instance_cfg = os.path.join(config_dir, f"hedac_px4_params_{seq_idx}.yaml")
        fallback_cfg = os.path.join(config_dir, "hedac_px4_params_0.yaml")
        config_path = (
            per_instance_cfg if os.path.exists(per_instance_cfg) else fallback_cfg
        )

        nodes.append(
            Node(
                package="hedac_ros2",
                executable="hedac_px4_node",
                name=f"hedac_px4_node_{seq_idx}",
                output="screen",
                parameters=[
                    config_path,
                    # Flat-dict inline override: keys are parameter names, takes
                    # precedence over the YAML file loaded above.
                    {"ros.fmu_prefix": prefix},
                ],
            )
        )

    nodes.append(
        Node(
            package="hedac_ros2",
            executable="gp_server",
            name="hedac_gp_server",
            output="screen",
            parameters=[
                gp_cfg,
                {"gp_server.fmu_prefixes": fmu_prefixes},
            ],
        )
    )

    # Visualizer node for debugging; can be launched separately if desired
    nodes.append(
        Node(
            package="hedac_ros2",
            executable="hedac_matplotlib_visualizer",
            name="hedac_matplotlib_visualizer",
            output="screen",
            parameters=[
                {"num_robots": len(instances)},
                {"px4_instances": ",".join(str(i) for i in instances)},
            ],
        )
    )
    return nodes


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("hedac_ros2")
    default_config_dir = os.path.join(package_share, "config")
    default_gp_server_config_path = os.path.join(
        package_share, "config", "gp_server_config.yaml"
    )

    px4_instances_arg = DeclareLaunchArgument(
        "px4_instances",
        default_value="1,2",
        description=(
            "Comma-separated list of PX4 instance numbers to spawn HEDAC nodes for, "
            "e.g. '1,2,3' or '10,11'. When set, overrides num_robots and px4_instance_offset."
        ),
    )
    num_robots_arg = DeclareLaunchArgument(
        "num_robots",
        default_value="1",
        description=(
            "Number of robot HEDAC node instances to spawn. "
            "Used together with px4_instance_offset when px4_instances is not set."
        ),
    )
    px4_instance_offset_arg = DeclareLaunchArgument(
        "px4_instance_offset",
        default_value="0",
        description=(
            "PX4 instance number for the first robot. Subsequent robots get offset+1, offset+2, ... "
            "Set to 1 when your fleet uses instances 1,2,3,... (recommended for multi-robot). "
            "Ignored if px4_instances is set explicitly."
        ),
    )
    hedac_config_dir_arg = DeclareLaunchArgument(
        "hedac_config_dir",
        default_value=default_config_dir,
        description="Directory containing per-robot hedac_px4_params_<i>.yaml config files.",
    )
    gp_server_config_arg = DeclareLaunchArgument(
        "gp_server_config_path",
        default_value=default_gp_server_config_path,
        description="Path to GP server YAML configuration file.",
    )

    return LaunchDescription(
        [
            px4_instances_arg,
            num_robots_arg,
            px4_instance_offset_arg,
            hedac_config_dir_arg,
            gp_server_config_arg,
            OpaqueFunction(function=launch_setup),
        ]
    )
