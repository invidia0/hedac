#!/usr/bin/env python3
"""ROS 2 bridge between HEDAC ergodic control and PX4 typed command vectors."""

import math
import os
from typing import Optional

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import OccupancyGrid
from px4_msgs.msg import VehicleLocalPosition, VtolVehicleStatus
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, Float32MultiArray

from hedac_ros2.core import HEDACAlgorithm, MapLoader
from hedac_ros2.models import VirtualAgent


class HEDACPX4Node(Node):
    """ROS node that reads PX4 local pose and publishes typed command vectors."""

    def __init__(self) -> None:
        super().__init__("hedac_px4_node")

        # Declare all parameters with defaults
        self.declare_parameter("simulation.dt", 0.1)
        self.declare_parameter("simulation.random_seed", 42)
        self.declare_parameter("heat_equation.alpha", 0.5)
        self.declare_parameter("heat_equation.source_strength", 3.0)
        self.declare_parameter("heat_equation.beta", 8000.0)
        self.declare_parameter("heat_equation.local_cooling", 0.1)
        self.declare_parameter("heat_equation.cfl_safety", 1.0)
        self.declare_parameter("agents.max_velocity", 15.0)
        self.declare_parameter("agents.agent_radius", 45.0)
        self.declare_parameter("agents.min_kernel_val", 1e-8)
        self.declare_parameter("agents.wall_avoidance_weight", 1.0)
        self.declare_parameter("agents.observations_range", 45.0)
        self.declare_parameter("gpr.obs_per_step", 10)
        self.declare_parameter("gpr.obs_noise_std", 0.1)
        self.declare_parameter("gpr.max_obs_dataset_size", 1000)
        self.declare_parameter("map.size", [300, 300])
        self.declare_parameter("map.resolution", 1.0)
        self.declare_parameter("map.path", "")
        self.declare_parameter("ros.fmu_prefix", "")
        self.declare_parameter("ros.command_topic", "command")
        self.declare_parameter("ros.enable_fw_topic", "request_fw")
        self.declare_parameter(
            "ros.vehicle_local_position_topic", "/fmu/out/vehicle_local_position"
        )
        self.declare_parameter("ros.true_goal_density_topic", "/hedac/true_goal_density")
        self.declare_parameter("ros.control_rate_hz", 60.0)
        self.declare_parameter("ros.obs_publish_rate_hz", 1.0)
        self.declare_parameter("ros.px4_anchor_xy", [100.0, 100.0])
        self.declare_parameter("ros.boundary_enabled", True)
        self.declare_parameter("ros.boundary_margin_cells", 50.0)
        self.declare_parameter("ros.boundary_weight", 3.0)

        np.random.seed(int(self._p("simulation.random_seed")))

        # Cache commonly used params
        self.fmu_prefix = str(self._p("ros.fmu_prefix") or "")
        self.command_topic = str(self._p("ros.command_topic") or "command")
        self.enable_fw_topic = str(self._p("ros.enable_fw_topic") or "request_fw")
        self.vehicle_local_position_topic = str(
            self._p("ros.vehicle_local_position_topic")
            or "/fmu/out/vehicle_local_position"
        )
        self.true_goal_density_topic = str(
            self._p("ros.true_goal_density_topic") or "/hedac/true_goal_density"
        )
        if not self.true_goal_density_topic.startswith("/"):
            self.true_goal_density_topic = "/" + self.true_goal_density_topic

        self.control_rate_hz = float(self._p("ros.control_rate_hz") or 10.0)
        self.obs_publish_rate_hz = float(self._p("ros.obs_publish_rate_hz") or 1.0)
        self.resolution = float(self._p("map.resolution"))

        px4_anchor_xy_val = self._p("ros.px4_anchor_xy")
        self.px4_anchor_xy = (
            None
            if not px4_anchor_xy_val
            else np.array(px4_anchor_xy_val, dtype=float).reshape(2)
        )
        self.px4_to_map_offset_xy: Optional[np.ndarray] = None

        self.boundary_enabled = bool(self._p("ros.boundary_enabled"))
        self.boundary_margin_cells = float(self._p("ros.boundary_margin_cells") or 50.0)
        self.boundary_weight = float(self._p("ros.boundary_weight") or 3.0)

        if self.control_rate_hz <= 0.0:
            self.get_logger().warn("ros.control_rate_hz must be > 0. Using 10.0 Hz.")
            self.control_rate_hz = 10.0

        self.map_loader = self._create_map_loader()
        self.map_array = self.map_loader.load()
        self.goal_density: Optional[np.ndarray] = None
        self.gp_combined_map: Optional[np.ndarray] = None
        self.hedac: Optional[HEDACAlgorithm] = None
        self.timer = None
        self.obs_timer = None

        self.obs_noise_std = float(self._p("gpr.obs_noise_std"))
        self.obs_per_step = int(self._p("gpr.obs_per_step"))
        self.max_size = int(self._p("gpr.max_obs_dataset_size"))

        # Observations dataset accumulator for GP server
        self.observations_dataset: np.ndarray = np.empty((0, 3), dtype=float)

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
        self.warned_no_valid_xy = False
        self.last_log_ns: Optional[int] = None
        self.last_clip_log_ns: Optional[int] = None
        self.step_num = 0
        self.last_heading_rad = 0.0
        self.fw_request_sent = False

        self.vtol_vehicle_status = VtolVehicleStatus()
        self.create_subscription(
            VtolVehicleStatus,
            self._topic("/fmu/out/vtol_vehicle_status"),
            self._vtol_cb,
            px4_qos,
        )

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
        self.map_position_publisher = self.create_publisher(
            Float32MultiArray,
            self._topic("hedac/map_position"),
            command_qos,
        )
        self.request_fw_publisher = self.create_publisher(
            Empty,
            self._topic(self.enable_fw_topic),
            command_qos,
        )

        # Observations publisher for GP server
        obs_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.obs_data_publisher = self.create_publisher(
            Float32MultiArray,
            self._topic("hedac/observations"),
            obs_qos,
        )

        true_goal_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            OccupancyGrid,
            self.true_goal_density_topic,
            self._true_goal_density_cb,
            true_goal_qos,
        )

        sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            OccupancyGrid,
            "gp_server/combined_density",
            self._gp_combined_cb,
            sub_qos,
        )

        self.get_logger().info(
            "HEDAC PX4 node started "
            f"map={self.map_array.shape} "
            f"cmd_topic={resolved_cmd_topic} pos_topic={resolved_pos_topic} "
            f"rate={self.control_rate_hz:.1f}Hz"
        )
        self.get_logger().info(
            f"Waiting for true goal density on {self.true_goal_density_topic} before starting control timers."
        )
        self.get_logger().info(
            f"PX4 anchor mapping {'enabled' if self.px4_anchor_xy is not None else 'disabled'} "
            f"anchor={None if self.px4_anchor_xy is None else self.px4_anchor_xy.tolist()}"
        )
        self.get_logger().info(
            f"Boundary repulsion enabled={self.boundary_enabled} "
            f"margin={self.boundary_margin_cells:.1f} weight={self.boundary_weight:.2f}"
        )

    def _p(self, name: str):
        """Get parameter value by name."""
        return self.get_parameter(name).value

    def _vtol_cb(self, msg: VtolVehicleStatus) -> None:
        self.vtol_vehicle_status = msg

    def _is_vtol_fw(self) -> bool:
        return (
            self.vtol_vehicle_status.vehicle_vtol_state
            == VtolVehicleStatus.VEHICLE_VTOL_STATE_FW
        )

    def _occupancy_to_float_map(self, msg: OccupancyGrid) -> np.ndarray:
        w, h = int(msg.info.width), int(msg.info.height)
        if w <= 0 or h <= 0:
            raise ValueError("OccupancyGrid width/height must be > 0")

        data = np.array(msg.data, dtype=float)
        if data.size != h * w:
            raise ValueError(
                f"OccupancyGrid data size mismatch: got {data.size}, expected {h * w}"
            )

        float_map = data.reshape((h, w))
        float_map[float_map < 0.0] = 0.0
        return float_map / 100.0

    def _true_goal_density_cb(self, msg: OccupancyGrid) -> None:
        try:
            goal_density = self._occupancy_to_float_map(msg)
        except ValueError as exc:
            self.get_logger().warn(f"Ignoring invalid true goal density message: {exc}")
            return

        if goal_density.shape != self.map_array.shape:
            self.get_logger().warn(
                "Ignoring true goal density with mismatched shape "
                f"{goal_density.shape}; expected {self.map_array.shape}."
            )
            return

        self.goal_density = goal_density
        self._initialize_hedac_if_ready()

    def _gp_combined_cb(self, msg: OccupancyGrid) -> None:
        try:
            gp_map = self._occupancy_to_float_map(msg)
        except ValueError as exc:
            self.get_logger().warn(f"Ignoring invalid GP combined map message: {exc}")
            return

        if gp_map.shape != self.map_array.shape:
            self.get_logger().warn(
                "Ignoring GP combined density with mismatched shape "
                f"{gp_map.shape}; expected {self.map_array.shape}."
            )
            return

        self.gp_combined_map = gp_map

    def _create_map_loader(self) -> MapLoader:
        map_path = str(self._p("map.path")).strip()
        resolution = float(self._p("map.resolution"))

        if map_path:
            if not os.path.isabs(map_path):
                package_share = get_package_share_directory("hedac_ros2")
                map_path = os.path.join(package_share, map_path)
            return MapLoader(map_path=map_path, resolution=resolution)

        size = self._p("map.size")
        if len(size) != 2:
            raise ValueError("map.size must contain exactly two values: [height, width]")
        size_tuple = (int(size[0]), int(size[1]))
        return MapLoader(size=size_tuple, resolution=resolution)

    def _initialize_hedac_if_ready(self) -> None:
        if self.goal_density is None or self.hedac is not None:
            return

        self.hedac = HEDACAlgorithm(
            map_loader=self.map_loader,
            goal_density=self.goal_density,
            dt=float(self._p("simulation.dt")),
            alpha=float(self._p("heat_equation.alpha")),
            source_strength=float(self._p("heat_equation.source_strength")),
            beta=float(self._p("heat_equation.beta")),
            local_cooling=float(self._p("heat_equation.local_cooling")),
            cfl_safety=float(self._p("heat_equation.cfl_safety")),
            max_velocity=float(self._p("agents.max_velocity")),
            agent_radius=float(self._p("agents.agent_radius")),
            min_kernel_val=float(self._p("agents.min_kernel_val")),
            wall_avoidance_weight=float(self._p("agents.wall_avoidance_weight")),
            resolution=self.resolution,
        )

        if self.external_agent is not None:
            self.hedac.set_external_agent(self.external_agent)

        timer_period = 1.0 / self.control_rate_hz
        self.timer = self.create_timer(timer_period, self._timer_callback)

        if self.obs_publish_rate_hz > 0.0:
            self.obs_timer = self.create_timer(
                1.0 / self.obs_publish_rate_hz, self._obs_publish_callback
            )

        self.get_logger().info(
            "Received true goal density and initialized HEDAC control pipeline."
        )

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

    def _vehicle_local_position_cb(self, msg: VehicleLocalPosition) -> None:
        self.vehicle_local_position = msg

        if (not msg.xy_valid) or (not np.isfinite(msg.x)) or (not np.isfinite(msg.y)):
            if not self.warned_no_valid_xy:
                self.get_logger().warn(
                    "Waiting for valid XY local position feedback before requesting FW transition."
                )
                self.warned_no_valid_xy = True
            return

        heading = float(msg.heading)
        if not np.isfinite(heading):
            heading = self.last_heading_rad

        raw_xy = np.array([float(msg.x), float(msg.y)], dtype=float)
        if self.px4_anchor_xy is not None and self.px4_to_map_offset_xy is None:
            self.px4_to_map_offset_xy = self.px4_anchor_xy - raw_xy
            self.get_logger().info(
                f"Initialized PX4->map offset raw=({raw_xy[0]:.1f},{raw_xy[1]:.1f}) "
                f"anchor=({self.px4_anchor_xy[0]:.1f},{self.px4_anchor_xy[1]:.1f}) "
                f"offset=({self.px4_to_map_offset_xy[0]:.1f},{self.px4_to_map_offset_xy[1]:.1f})"
            )
        mapped_xy = (
            raw_xy
            if self.px4_to_map_offset_xy is None
            else raw_xy + self.px4_to_map_offset_xy
        )

        pos_msg = Float32MultiArray()
        pos_msg.data = [float(mapped_xy[0]), float(mapped_xy[1])]  # [North_map, East_map]
        self.map_position_publisher.publish(pos_msg)

        if self.external_agent is None:
            self.external_agent = VirtualAgent(
                x0=mapped_xy.copy(),
                theta0=heading,
                observations_range=float(self._p("agents.observations_range")),
                observations_count=int(self._p("gpr.obs_per_step")),
                agent_id=0,
            )
            if self.hedac is not None:
                self.hedac.set_external_agent(self.external_agent)
            self.get_logger().info(
                "Initialized HEDAC external agent proxy with initial PX4 position "
                f"raw=({raw_xy[0]:.1f}, {raw_xy[1]:.1f}) map=({mapped_xy[0]:.1f}, {mapped_xy[1]:.1f}) "
                f"heading={heading:.2f} rad."
            )
            return

        self.external_agent.update_pose(
            float(mapped_xy[0]),
            float(mapped_xy[1]),
            heading,
        )

    def _map_clamped_position(self, x: float, y: float) -> tuple[np.ndarray, bool]:
        max_x = float(self.map_array.shape[1] - 1)
        max_y = float(self.map_array.shape[0] - 1)

        clamped_x = float(np.clip(x, 0.0, max_x))
        clamped_y = float(np.clip(y, 0.0, max_y))
        was_clamped = not (math.isclose(x, clamped_x) and math.isclose(y, clamped_y))

        return np.array([clamped_x, clamped_y], dtype=float), was_clamped

    def _obs_publish_callback(self) -> None:
        """Sense environment, accumulate observations, and publish to GP server."""
        if self.external_agent is None or self.goal_density is None or self.hedac is None:
            return

        new_obs = self.external_agent.sense_environment_gp(
            self.goal_density,
            noise_std=self.obs_noise_std,
            n_samples=self.obs_per_step,
        )

        if new_obs.size > 0:
            if self.observations_dataset.size == 0:
                self.observations_dataset = new_obs
            else:
                self.observations_dataset = np.vstack(
                    (self.observations_dataset, new_obs)
                )

            if self.max_size > 0 and self.observations_dataset.shape[0] > self.max_size:
                self.observations_dataset = self.observations_dataset[-self.max_size:]

        if self.observations_dataset.size > 0:
            flat = self.observations_dataset.flatten().tolist()
            self.obs_data_publisher.publish(Float32MultiArray(data=flat))

    def _timer_callback(self) -> None:
        if self.hedac is None:
            return

        if self.vehicle_local_position is None:
            if not self.warned_no_position:
                self.get_logger().warn(
                    "Waiting for vehicle local position before publishing command vectors."
                )
                self.warned_no_position = True
            return

        pose = self.vehicle_local_position
        if (not pose.xy_valid) or (not np.isfinite(pose.x)) or (not np.isfinite(pose.y)):
            if not self.warned_no_valid_xy:
                self.get_logger().warn(
                    "Waiting for valid XY local position feedback before requesting FW transition."
                )
                self.warned_no_valid_xy = True
            return

        if self.external_agent is None:
            if not self.warned_no_agent:
                self.get_logger().warn("Waiting for external agent initialization from PX4 pose.")
                self.warned_no_agent = True
            return

        if not self.fw_request_sent:
            self.request_fw_publisher.publish(Empty())
            self.get_logger().info("Published Empty message to request FW mode.")
            self.fw_request_sent = True
            return

        if not self._is_vtol_fw():
            return

        raw_px4_x = float(pose.x)
        raw_px4_y = float(pose.y)
        mapped_px4_x = raw_px4_x
        mapped_px4_y = raw_px4_y
        if self.px4_to_map_offset_xy is not None:
            mapped_px4_x += float(self.px4_to_map_offset_xy[0])
            mapped_px4_y += float(self.px4_to_map_offset_xy[1])
        map_xy, was_clamped = self._map_clamped_position(mapped_px4_x, mapped_px4_y)

        current_heading = float(pose.heading)
        if not np.isfinite(current_heading):
            current_heading = self.last_heading_rad

        if self.gp_combined_map is not None:
            self.hedac.update_goal_density(self.gp_combined_map)
        else:
            self.hedac.update_goal_density(np.ones_like(self.map_array, dtype=float))

        _desired_velocity, desired_heading = self.hedac.compute_velocity_heading_command(
            map_xy,
            heading=current_heading,
        )
        self.step_num += 1

        if not np.isfinite(desired_heading):
            desired_heading = current_heading

        boundary_rep_x = 0.0
        boundary_rep_y = 0.0
        if self.boundary_enabled and self.boundary_margin_cells > 0.0:
            margin = self.boundary_margin_cells
            max_x = float(self.map_array.shape[1] - 1)
            max_y = float(self.map_array.shape[0] - 1)
            x = float(map_xy[0])
            y = float(map_xy[1])

            if x < margin:
                boundary_rep_x += (margin - x) / margin
            elif x > (max_x - margin):
                boundary_rep_x -= (x - (max_x - margin)) / margin

            if y < margin:
                boundary_rep_y += (margin - y) / margin
            elif y > (max_y - margin):
                boundary_rep_y -= (y - (max_y - margin)) / margin

            if (boundary_rep_x * boundary_rep_x + boundary_rep_y * boundary_rep_y) > 1e-12:
                adjusted_x = math.cos(desired_heading) + self.boundary_weight * boundary_rep_x
                adjusted_y = math.sin(desired_heading) + self.boundary_weight * boundary_rep_y
                adjusted_norm = math.hypot(adjusted_x, adjusted_y)
                if adjusted_norm > 1e-9:
                    desired_heading = math.atan2(adjusted_y, adjusted_x)

        self.last_heading_rad = desired_heading

        cmd_vx = math.cos(desired_heading)
        cmd_vy = math.sin(desired_heading)
        self.command_publisher.publish(Float32MultiArray(data=[cmd_vx, cmd_vy, 1.0]))

        now_ns = self.get_clock().now().nanoseconds
        if was_clamped and (
            self.last_clip_log_ns is None or (now_ns - self.last_clip_log_ns) >= 1_000_000_000
        ):
            self.last_clip_log_ns = now_ns

        if self.last_log_ns is None or (now_ns - self.last_log_ns) >= 1_000_000_000:
            erg_metric = float("nan")
            if self.hedac.ergodic_metrics:
                erg_metric = float(self.hedac.ergodic_metrics[-1])

            gp_active = self.gp_combined_map is not None
            n_obs = self.observations_dataset.shape[0]
            self.get_logger().info(
                f"erg={erg_metric:.4f} "
                f"pos=({map_xy[0]:.0f},{map_xy[1]:.0f}) "
                f"gp={'active' if gp_active else 'inactive'} "
                f"obs={n_obs} "
                f"OK"
            )
            self.last_log_ns = now_ns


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
