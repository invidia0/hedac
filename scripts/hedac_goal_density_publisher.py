#!/usr/bin/env python3
"""Publish static true goal density as a latched OccupancyGrid."""

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from hedac_ros2.utils import create_gaussian_goal_density


class HEDACGoalDensityPublisher(Node):
    """Publish obstacle-free Gaussian goal density for all HEDAC PX4 nodes."""

    def __init__(self) -> None:
        super().__init__("hedac_goal_density_publisher")

        self.declare_parameter("map.size", [300, 300])
        self.declare_parameter("map.resolution", 1.0)
        self.declare_parameter("goal_density.mean", [200.0, 200.0])
        self.declare_parameter("goal_density.cov", [700.0, 0.0, 0.0, 700.0])
        self.declare_parameter("ros.true_goal_density_topic", "/hedac/true_goal_density")
        self.declare_parameter("ros.frame_id", "map")

        self.map_size = self._read_map_size()
        self.resolution = float(self._p("map.resolution"))
        self.frame_id = str(self._p("ros.frame_id") or "map")

        topic = str(self._p("ros.true_goal_density_topic") or "/hedac/true_goal_density").strip()
        if not topic:
            raise ValueError("ros.true_goal_density_topic cannot be empty")
        if not topic.startswith("/"):
            topic = "/" + topic

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.publisher = self.create_publisher(OccupancyGrid, topic, qos)

        self.goal_density = self._create_goal_density()
        self.publisher.publish(self._make_occupancy_grid(self.goal_density))

        self.get_logger().info(
            f"Published true goal density once on {topic} "
            f"shape={self.map_size} resolution={self.resolution:.3f}"
        )

    def _p(self, name: str):
        return self.get_parameter(name).value

    def _read_map_size(self) -> tuple[int, int]:
        size = self._p("map.size")
        if len(size) != 2:
            raise ValueError("map.size must contain exactly two values: [height, width]")

        height, width = int(size[0]), int(size[1])
        if height <= 0 or width <= 0:
            raise ValueError("map.size values must be positive")

        return (height, width)

    def _create_goal_density(self) -> np.ndarray:
        height, width = self.map_size

        mean_array = np.array(self._p("goal_density.mean"), dtype=float).reshape(1, 2)
        cov_array = np.array(self._p("goal_density.cov"), dtype=float).reshape(1, 2, 2)

        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
        grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

        map_array = np.zeros(self.map_size, dtype=np.int32)
        return create_gaussian_goal_density(
            grid_points,
            mean_array,
            cov_array,
            self.map_size,
            map_array,
        )

    def _make_occupancy_grid(self, density_map: np.ndarray) -> OccupancyGrid:
        msg = OccupancyGrid()
        now = self.get_clock().now().to_msg()

        msg.header.stamp = now
        msg.header.frame_id = self.frame_id
        msg.info.map_load_time = now
        msg.info.resolution = float(self.resolution)
        msg.info.width = int(self.map_size[1])
        msg.info.height = int(self.map_size[0])
        msg.info.origin.orientation.w = 1.0

        normalized = np.nan_to_num(density_map, copy=True)
        normalized = np.clip(normalized, 0.0, 1.0)
        occ = np.round(normalized * 100.0).astype(np.int8)
        msg.data = occ.flatten().tolist()

        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HEDACGoalDensityPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
