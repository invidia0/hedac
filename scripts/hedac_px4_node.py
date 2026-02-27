#!/usr/bin/env python3
"""ROS 2 bridge between HEDAC ergodic control and PX4 typed command vectors."""

import math
import os
from typing import Optional

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from px4_msgs.msg import VehicleLocalPosition
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker

from hedac_ros2.core.base import HEDACParams, MapLoader
from hedac_ros2.core.hedac import HEDACAlgorithm
from hedac_ros2.models.agents import VirtualAgent
from hedac_ros2.utils.math_utils import min_max_normalize


def create_gaussian_goal_density(
    map_loader: MapLoader, num_peaks: int = 3
) -> np.ndarray:
    """Create a Gaussian-mixture goal density map on free cells."""
    map_array = map_loader.load()
    free_cells = map_loader.get_free_cells()

    height, width = map_array.shape
    x = np.arange(width)
    y = np.arange(height)
    grid_x, grid_y = np.meshgrid(x, y)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    if len(free_cells) > num_peaks:
        indices = np.random.choice(len(free_cells), num_peaks, replace=False)
        means = free_cells[indices].astype(float)
        means = means[:, [1, 0]]
    else:
        means = np.random.rand(num_peaks, 2) * np.array([width, height])

    covariances = np.array(
        [[[width / 3, 0], [0, height / 3]] for _ in range(num_peaks)]
    )

    density = np.zeros(height * width)
    for mean, cov in zip(means, covariances):
        diff = grid_points - mean
        inv_cov = np.linalg.inv(cov)
        det_cov = np.linalg.det(cov)

        exponent = -0.5 * np.sum(diff @ inv_cov * diff, axis=1)
        coefficient = 1 / np.sqrt((2 * np.pi) ** 2 * det_cov)
        density += coefficient * np.exp(exponent)

    density = min_max_normalize(density)
    density_map = density.reshape(height, width)
    density_map = density_map * (map_array == 0)
    density_map = density_map / (np.sum(density_map) + 1e-10)

    return density_map


def _yaw_to_quaternion_components(yaw: float) -> tuple[float, float]:
    half_yaw = 0.5 * yaw
    return math.sin(half_yaw), math.cos(half_yaw)


class HEDACPX4Node(Node):
    """ROS node that reads PX4 local pose and publishes typed command vectors."""

    def __init__(self) -> None:
        super().__init__("hedac_px4_node")

        package_share = get_package_share_directory("hedac_ros2")
        default_config = os.path.join(package_share, "config", "hedac_px4_params.yaml")

        self.declare_parameter("hedac_config_path", default_config)
        config_path = str(self.get_parameter("hedac_config_path").value).strip()
        if not config_path:
            raise ValueError(
                "Parameter hedac_config_path is empty. Provide a HEDAC YAML config path."
            )

        if not os.path.isabs(config_path):
            config_path = os.path.abspath(config_path)

        self.config_path = config_path
        self.params = HEDACParams.from_yaml(self.config_path)

        np.random.seed(int(self.params.random_seed))

        self.map_loader = self._create_map_loader()
        self.map_array = self.map_loader.load()
        self.goal_density = self._create_goal_density()
        self.hedac = HEDACAlgorithm(self.params, self.map_loader, self.goal_density)

        self.fmu_prefix = str(self.params.get("ros.fmu_prefix", "") or "")
        self.command_topic = str(self.params.get("ros.command_topic", "command") or "command")
        self.vehicle_local_position_topic = str(
            self.params.get(
                "ros.vehicle_local_position_topic", "/fmu/out/vehicle_local_position"
            )
            or "/fmu/out/vehicle_local_position"
        )
        self.control_rate_hz = float(self.params.get("ros.control_rate_hz", 10.0) or 10.0)

        self.viz_enabled = bool(self.params.get("ros.viz_enabled", False))
        self.viz_rate_hz = float(self.params.get("ros.viz_rate_hz", 1.0) or 1.0)
        self.viz_topic_prefix = str(
            self.params.get("ros.viz_topic_prefix", "hedac/debug") or "hedac/debug"
        ).strip("/")
        if not self.viz_topic_prefix:
            self.viz_topic_prefix = "hedac/debug"
        self.viz_frame_id = str(self.params.get("ros.viz_frame_id", "map") or "map")
        self.viz_max_traj_points = int(self.params.get("ros.viz_max_traj_points", 2000) or 2000)
        self.viz_mesh_resource = str(self.params.get("ros.viz_mesh_resource", "") or "").strip()
        self.viz_mesh_scale = float(self.params.get("ros.viz_mesh_scale", 1.0) or 1.0)

        if self.control_rate_hz <= 0.0:
            self.get_logger().warn("ros.control_rate_hz must be > 0. Using 10.0 Hz.")
            self.control_rate_hz = 10.0
        if self.viz_enabled and self.viz_rate_hz <= 0.0:
            self.get_logger().warn("ros.viz_rate_hz must be > 0. Disabling visualization publishers.")
            self.viz_enabled = False

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        command_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.vehicle_local_position: Optional[VehicleLocalPosition] = None
        self.external_agent: Optional[VirtualAgent] = None
        self.warned_no_position = False
        self.warned_no_agent = False
        self.last_log_ns: Optional[int] = None
        self.last_clip_log_ns: Optional[int] = None
        self.step_num = 0
        self.last_heading_rad = 0.0

        resolved_pos_topic = self._topic(self.vehicle_local_position_topic)
        resolved_cmd_topic = self._topic(self.command_topic)

        self.create_subscription(
            VehicleLocalPosition,
            resolved_pos_topic,
            self._vehicle_local_position_cb,
            px4_qos,
        )
        self.command_publisher = self.create_publisher(
            Float32MultiArray,
            resolved_cmd_topic,
            command_qos,
        )

        timer_period = 1.0 / self.control_rate_hz
        self.timer = self.create_timer(timer_period, self._timer_callback)

        self.pose_publisher = None
        self.path_publisher = None
        self.density_publisher = None
        self.marker_publisher = None
        if self.viz_enabled:
            topic_prefix = self.viz_topic_prefix
            self.pose_publisher = self.create_publisher(
                PoseStamped, self._topic(f"{topic_prefix}/pose"), 1
            )
            self.path_publisher = self.create_publisher(
                Path, self._topic(f"{topic_prefix}/path"), 1
            )
            self.density_publisher = self.create_publisher(
                OccupancyGrid, self._topic(f"{topic_prefix}/combined_density"), 1
            )
            self.marker_publisher = self.create_publisher(
                Marker, self._topic(f"{topic_prefix}/vtol_marker"), 1
            )
            self.viz_timer = self.create_timer(1.0 / self.viz_rate_hz, self._viz_timer_callback)

        self.get_logger().info(
            "HEDAC PX4 node started "
            f"config={self.config_path} map={self.map_array.shape} "
            f"cmd_topic={resolved_cmd_topic} pos_topic={resolved_pos_topic} "
            f"rate={self.control_rate_hz:.1f}Hz viz={'on' if self.viz_enabled else 'off'}"
        )

    def _create_map_loader(self) -> MapLoader:
        map_config = self.params.map_config

        map_path = map_config.get("path")
        if map_path is not None:
            map_path_str = str(map_path)
            if not os.path.isabs(map_path_str):
                config_dir = os.path.dirname(self.config_path)
                map_path_str = os.path.join(config_dir, map_path_str)
            return MapLoader(map_path=map_path_str, resolution=float(self.params.resolution))

        size = map_config.get("size", [50, 50])
        if len(size) != 2:
            raise ValueError("map.size must contain exactly two values: [height, width]")

        size_tuple = (int(size[0]), int(size[1]))
        return MapLoader(size=size_tuple, resolution=float(self.params.resolution))

    def _create_goal_density(self) -> np.ndarray:
        goal_config = self.params.get("goal_density", {})
        goal_type = str(goal_config.get("type", "gaussian_mixture"))

        if goal_type == "gaussian_mixture":
            num_peaks = int(goal_config.get("num_peaks", 3) or 3)
            return create_gaussian_goal_density(self.map_loader, num_peaks=num_peaks)

        if goal_type == "uniform":
            goal_density = np.ones_like(self.map_array, dtype=float)
            goal_density[self.map_array == 1] = 0.0
            goal_density = goal_density / (np.sum(goal_density) + 1e-10)
            return goal_density

        if goal_type == "file":
            file_path = goal_config.get("file_path")
            if file_path is None:
                raise ValueError("goal_density.file_path is required when type='file'")
            file_path_str = str(file_path)
            if not os.path.isabs(file_path_str):
                config_dir = os.path.dirname(self.config_path)
                file_path_str = os.path.join(config_dir, file_path_str)
            return np.load(file_path_str)

        raise ValueError(f"Unknown goal_density type: {goal_type}")

    def _topic(self, topic_name: str) -> str:
        topic = topic_name.strip()
        if not topic:
            raise ValueError("Topic name cannot be empty")
        if not topic.startswith("/"):
            topic = "/" + topic

        prefix = self.fmu_prefix.strip()
        if not prefix:
            return topic
        if not prefix.startswith("/"):
            prefix = "/" + prefix

        return f"{prefix}{topic}"

    def _mesh_resource_uri(self) -> str:
        if not self.viz_mesh_resource:
            return ""

        if self.viz_mesh_resource.startswith("package://") or self.viz_mesh_resource.startswith("file://"):
            return self.viz_mesh_resource

        if os.path.isabs(self.viz_mesh_resource):
            return f"file://{self.viz_mesh_resource}"

        resolved = os.path.join(os.path.dirname(self.config_path), self.viz_mesh_resource)
        return f"file://{os.path.abspath(resolved)}"

    def _vehicle_local_position_cb(self, msg: VehicleLocalPosition) -> None:
        self.vehicle_local_position = msg

        heading = float(msg.heading)
        if not np.isfinite(heading):
            heading = self.last_heading_rad

        if self.external_agent is None:
            self.external_agent = VirtualAgent(
                x0=np.array([float(msg.x), float(msg.y)], dtype=float),
                theta0=heading,
                sens_range=self.params.sens_range,
                agent_id=0,
            )
            self.hedac.set_external_agent(self.external_agent)
            self.get_logger().info(
                "Initialized HEDAC external agent proxy with initial PX4 position "
                f"({msg.x:.1f}, {msg.y:.1f}) heading={heading:.2f} rad."
            )
            return

        self.external_agent.update_pose(
            float(msg.x),
            float(msg.y),
            heading,
            max_history=self.viz_max_traj_points,
        )

    def _map_clamped_position(self, x: float, y: float) -> tuple[np.ndarray, bool]:
        max_x = float(self.map_array.shape[1] - 1)
        max_y = float(self.map_array.shape[0] - 1)

        clamped_x = float(np.clip(x, 0.0, max_x))
        clamped_y = float(np.clip(y, 0.0, max_y))
        was_clamped = not (math.isclose(x, clamped_x) and math.isclose(y, clamped_y))

        return np.array([clamped_x, clamped_y], dtype=float), was_clamped

    def _timer_callback(self) -> None:
        if self.vehicle_local_position is None:
            if not self.warned_no_position:
                self.get_logger().warn(
                    "Waiting for vehicle local position before publishing command vectors."
                )
                self.warned_no_position = True
            return

        if self.external_agent is None:
            if not self.warned_no_agent:
                self.get_logger().warn("Waiting for external agent initialization from PX4 pose.")
                self.warned_no_agent = True
            return

        pose = self.vehicle_local_position
        px4_x = float(pose.x)
        px4_y = float(pose.y)
        map_xy, was_clamped = self._map_clamped_position(px4_x, px4_y)

        current_heading = float(pose.heading)
        if not np.isfinite(current_heading):
            current_heading = self.last_heading_rad

        desired_velocity, desired_heading = self.hedac.compute_velocity_heading_command(
            map_xy,
            heading=current_heading,
            step_num=self.step_num,
        )
        self.step_num += 1

        if not np.isfinite(desired_heading):
            desired_heading = current_heading
        self.last_heading_rad = desired_heading

        cmd_vx = math.cos(desired_heading)
        cmd_vy = math.sin(desired_heading)
        self.command_publisher.publish(Float32MultiArray(data=[cmd_vx, cmd_vy, 1.0]))

        now_ns = self.get_clock().now().nanoseconds
        if was_clamped and (
            self.last_clip_log_ns is None or (now_ns - self.last_clip_log_ns) >= 1_000_000_000
        ):
            self.get_logger().warn(
                "PX4 local position outside HEDAC map bounds; clipping applied "
                f"px4=({px4_x:.1f}, {px4_y:.1f}) map=({map_xy[0]:.1f}, {map_xy[1]:.1f})."
            )
            self.last_clip_log_ns = now_ns

        if self.last_log_ns is None or (now_ns - self.last_log_ns) >= 1_000_000_000:
            erg_metric = float("nan")
            if self.hedac.ergodic_metrics:
                erg_metric = float(self.hedac.ergodic_metrics[-1])

            self.get_logger().info(
                f"Published cmd_vec=({cmd_vx:.2f},{cmd_vy:.2f},1) px4_xy=({px4_x:.1f},{px4_y:.1f}) "
                f"v_des=({desired_velocity[0]:.2f},{desired_velocity[1]:.2f}) "
                f"erg={erg_metric:.6f}"
            )
            self.last_log_ns = now_ns

    def _viz_timer_callback(self) -> None:
        if not self.viz_enabled:
            return
        if self.vehicle_local_position is None or self.external_agent is None:
            return

        now = self.get_clock().now().to_msg()
        heading = float(self.external_agent.heading)
        qz, qw = _yaw_to_quaternion_components(heading)

        pose_msg = PoseStamped()
        pose_msg.header.frame_id = self.viz_frame_id
        pose_msg.header.stamp = now
        pose_msg.pose.position.x = float(self.external_agent.position[0])
        pose_msg.pose.position.y = float(self.external_agent.position[1])
        pose_msg.pose.position.z = 0.0
        pose_msg.pose.orientation.z = qz
        pose_msg.pose.orientation.w = qw
        self.pose_publisher.publish(pose_msg)

        path_msg = Path()
        path_msg.header.frame_id = self.viz_frame_id
        path_msg.header.stamp = now
        for index, point in enumerate(self.external_agent.position_history):
            pose = PoseStamped()
            pose.header.frame_id = self.viz_frame_id
            pose.header.stamp = now
            pose.pose.position.x = float(point[0])
            pose.pose.position.y = float(point[1])
            pose.pose.position.z = 0.0

            if index < len(self.external_agent.heading_history):
                path_heading = float(self.external_agent.heading_history[index])
            else:
                path_heading = heading
            pose_qz, pose_qw = _yaw_to_quaternion_components(path_heading)
            pose.pose.orientation.z = pose_qz
            pose.pose.orientation.w = pose_qw
            path_msg.poses.append(pose)
        self.path_publisher.publish(path_msg)

        grid_msg = OccupancyGrid()
        grid_msg.header.frame_id = self.viz_frame_id
        grid_msg.header.stamp = now
        grid_msg.info.map_load_time = now
        grid_msg.info.resolution = float(self.params.resolution)
        grid_msg.info.width = int(self.map_array.shape[1])
        grid_msg.info.height = int(self.map_array.shape[0])
        grid_msg.info.origin.orientation.w = 1.0

        density = self.hedac.current_goal_density
        if density is None:
            density = self.goal_density
        density = min_max_normalize(np.nan_to_num(density, copy=False))
        occ_data = np.round(density * 100.0).astype(np.int8)
        occ_data[self.map_array == 1] = -1
        grid_msg.data = occ_data.flatten().tolist()
        self.density_publisher.publish(grid_msg)

        mesh_uri = self._mesh_resource_uri()
        if mesh_uri:
            marker_msg = Marker()
            marker_msg.header.frame_id = self.viz_frame_id
            marker_msg.header.stamp = now
            marker_msg.ns = "hedac_vtol"
            marker_msg.id = 0
            marker_msg.type = Marker.MESH_RESOURCE
            marker_msg.action = Marker.ADD
            marker_msg.mesh_resource = mesh_uri
            marker_msg.pose = pose_msg.pose
            marker_msg.scale.x = self.viz_mesh_scale
            marker_msg.scale.y = self.viz_mesh_scale
            marker_msg.scale.z = self.viz_mesh_scale
            marker_msg.color.a = 1.0
            marker_msg.color.r = 0.2
            marker_msg.color.g = 0.8
            marker_msg.color.b = 0.2
            self.marker_publisher.publish(marker_msg)


def main(args=None) -> None:
    node: Optional[HEDACPX4Node] = None
    try:
        rclpy.init(args=args)
        node = HEDACPX4Node()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
