import os

import yaml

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


def _compute_anchor_overrides_by_seq_idx(
    drones_config_path: str, anchor_base: float
) -> dict[int, list[float]]:
    if not drones_config_path:
        return {}
    if not os.path.exists(drones_config_path):
        print(
            f"[hedac launch] drones_config_path not found: '{drones_config_path}' — "
            "falling back to YAML ros.px4_anchor_xy values.",
            flush=True,
        )
        return {}

    with open(drones_config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    fleet = cfg.get("fleet") or []
    if not fleet:
        print(
            f"[hedac launch] no fleet entries in '{drones_config_path}' — "
            "falling back to YAML ros.px4_anchor_xy values.",
            flush=True,
        )
        return {}

    fleet_sorted = sorted(fleet, key=lambda drone: int(drone["instance"]))
    ref_pose = fleet_sorted[0].get("pose") or [0.0, 0.0]
    ref_n = float(ref_pose[0])
    ref_e = float(ref_pose[1])

    overrides: dict[int, list[float]] = {}
    for seq_idx, drone in enumerate(fleet_sorted):
        pose = drone.get("pose") or [0.0, 0.0]
        anchor = [
            anchor_base + (float(pose[0]) - ref_n),
            anchor_base + (float(pose[1]) - ref_e),
        ]
        overrides[seq_idx] = anchor

    return overrides


def _load_launch_defaults(package_share: str) -> dict[str, str]:
    default_config_dir = os.path.join(package_share, "config")
    defaults: dict[str, str] = {
        "px4_instances": "1,2",
        "px4_instance_offset": "0",
        "hedac_config_dir": default_config_dir,
        "goal_density_config_path": os.path.join(
            package_share, "config", "hedac_goal_density_publisher.yaml"
        ),
        "gp_server_config_path": os.path.join(
            package_share, "config", "gp_server_config.yaml"
        ),
        "drones_config_path": "/config/drones.yaml",
        "anchor_base": "100.0",
    }

    launch_params_path = os.path.join(package_share, "config", "hedac_launch_params.yaml")
    if not os.path.exists(launch_params_path):
        return defaults

    try:
        with open(launch_params_path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
    except Exception as exc:
        print(
            f"[hedac launch] failed to read '{launch_params_path}': {exc} — "
            "using built-in defaults.",
            flush=True,
        )
        return defaults

    for key in defaults:
        if key in loaded and loaded[key] is not None:
            defaults[key] = str(loaded[key])

    return defaults


def launch_setup(context, *args, **kwargs):
    instances = _parse_instances(context)
    config_dir = LaunchConfiguration("hedac_config_dir").perform(context)
    goal_density_cfg = LaunchConfiguration("goal_density_config_path").perform(context)
    gp_cfg = LaunchConfiguration("gp_server_config_path").perform(context)
    drones_cfg = LaunchConfiguration("drones_config_path").perform(context).strip()
    anchor_base = float(LaunchConfiguration("anchor_base").perform(context))
    launch_matplotlib_visualizer = LaunchConfiguration("launch_matplotlib_visualizer").perform(context)

    fmu_prefixes = [_instance_to_prefix(inst) for inst in instances]
    anchor_overrides = _compute_anchor_overrides_by_seq_idx(drones_cfg, anchor_base)

    nodes = [
        Node(
            package="hedac_ros2",
            executable="hedac_goal_density_publisher",
            name="hedac_goal_density_publisher",
            output="screen",
            parameters=[goal_density_cfg],
        )
    ]

    for seq_idx, inst in enumerate(instances):
        prefix = fmu_prefixes[seq_idx]
        # Use a per-instance YAML file when it exists, otherwise fall back to index-0 defaults.
        per_instance_cfg = os.path.join(config_dir, f"hedac_px4_params_{seq_idx}.yaml")
        fallback_cfg = os.path.join(config_dir, "hedac_px4_params_0.yaml")
        config_path = (
            per_instance_cfg if os.path.exists(per_instance_cfg) else fallback_cfg
        )

        params = [
            config_path,
            {"ros.fmu_prefix": prefix},
        ]
        if seq_idx in anchor_overrides:
            params.append({"ros.px4_anchor_xy": anchor_overrides[seq_idx]})

        nodes.append(
            Node(
                package="hedac_ros2",
                executable="hedac_px4_node",
                name=f"hedac_px4_node_{seq_idx}",
                output="screen",
                parameters=params,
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
                {"gp_server.px4_instances": ",".join(str(i) for i in instances)},
            ],
        )
    )

    # Visualizer node for debugging; can be launched separately if desired
    if launch_matplotlib_visualizer == "true":
        nodes.append(
            Node(
                package="hedac_ros2",
                executable="hedac_matplotlib_visualizer",
                name="hedac_matplotlib_visualizer",
            output="screen",
            parameters=[
                {"px4_instances": ",".join(str(i) for i in instances)},
            ],
        )
    )
    return nodes


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("hedac_ros2")
    launch_defaults = _load_launch_defaults(package_share)

    px4_instances_arg = DeclareLaunchArgument(
        "px4_instances",
        default_value=launch_defaults["px4_instances"],
        description=(
            "Comma-separated list of PX4 instance numbers to spawn HEDAC nodes for, "
            "e.g. '1,2,3' or '10,11'. When set, overrides num_robots and px4_instance_offset."
        ),
    )
    px4_instance_offset_arg = DeclareLaunchArgument(
        "px4_instance_offset",
        default_value=launch_defaults["px4_instance_offset"],
        description=(
            "PX4 instance number for the first robot. Subsequent robots get offset+1, offset+2, ... "
            "Set to 1 when your fleet uses instances 1,2,3,... (recommended for multi-robot). "
            "Ignored if px4_instances is set explicitly."
        ),
    )
    hedac_config_dir_arg = DeclareLaunchArgument(
        "hedac_config_dir",
        default_value=launch_defaults["hedac_config_dir"],
        description="Directory containing per-robot hedac_px4_params_<i>.yaml config files.",
    )
    goal_density_config_arg = DeclareLaunchArgument(
        "goal_density_config_path",
        default_value=launch_defaults["goal_density_config_path"],
        description="Path to true goal density publisher YAML configuration file.",
    )
    gp_server_config_arg = DeclareLaunchArgument(
        "gp_server_config_path",
        default_value=launch_defaults["gp_server_config_path"],
        description="Path to GP server YAML configuration file.",
    )
    drones_config_path_arg = DeclareLaunchArgument(
        "drones_config_path",
        default_value=launch_defaults["drones_config_path"],
        description=(
            "Path to drones.yaml used to derive per-robot ros.px4_anchor_xy from spawn poses."
        ),
    )
    anchor_base_arg = DeclareLaunchArgument(
        "anchor_base",
        default_value=launch_defaults["anchor_base"],
        description=(
            "Single shared anchor scalar (both North/East for reference robot)."
        ),
    )

    matplotlib_visualizer_arg = DeclareLaunchArgument(
        "launch_matplotlib_visualizer",
        default_value="true",
        description="Whether to launch the hedac_matplotlib_visualizer node for debugging.",
    )

    return LaunchDescription(
        [
            px4_instances_arg,
            px4_instance_offset_arg,
            hedac_config_dir_arg,
            goal_density_config_arg,
            gp_server_config_arg,
            drones_config_path_arg,
            anchor_base_arg,
            matplotlib_visualizer_arg,
            OpaqueFunction(function=launch_setup),
        ]
    )
