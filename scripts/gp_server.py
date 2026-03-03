#!/usr/bin/env python3
"""Gaussian Process ROS 2 server node for centralized multi-robot GP posterior."""

import os
from typing import Dict, Optional

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from std_msgs.msg import Float32MultiArray

from hedac_ros2.utils import min_max_normalize


def _instance_to_prefix(inst: int) -> str:
    """Convert a PX4 instance number to a ROS 2 topic prefix.

    Instance 0 → ``""``  (unprefixed, compatible with single-robot convention)
    Instance N → ``"/px4_N"``
    """
    return "" if inst == 0 else f"/px4_{inst}"


class GPServerNode(Node):
    """Centralized GP server that merges observations from all robots and publishes shared posterior."""

    def __init__(self) -> None:
        super().__init__("hedac_gp_server")

        # Map parameters
        self.declare_parameter("map.size", [200, 200])
        self.declare_parameter("map.resolution", 1.0)

        size = self._p("map.size")
        self.map_size = (int(size[0]), int(size[1]))
        self.resolution = float(self._p("map.resolution"))

        height, width = self.map_size
        self.map_array = np.zeros((height, width), dtype=np.int32)

        # Precompute grid points for GP prediction (H*W, 2)
        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
        self.grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))

        # GP model (same kernel as HEDACAlgorithm)
        kernel = C(1.0, constant_value_bounds=(1e-3, 1e3)) * RBF(
            length_scale=1.0, length_scale_bounds=(1e-3, 1e3)
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e1))
        self.gpr_model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-5,
            normalize_y=False,
            n_restarts_optimizer=1,
        )

        # GP config
        self.declare_parameter("gpr.min_samples", 2)
        self.declare_parameter("gpr.fit_interval", 10)
        self.declare_parameter("gpr.max_dataset_size", 0)  # 0 = unlimited
        self.declare_parameter("gpr.use_filter", False)
        self.declare_parameter("gpr.take_threshold", 0.15)
        self.declare_parameter("gpr.remove_threshold", -1.0)
        self.declare_parameter("gpr.gamma", 0.5)
        self.declare_parameter("gpr.flat_threshold", 0.2)

        self.min_samples = int(self._p("gpr.min_samples"))
        self.fit_interval = int(self._p("gpr.fit_interval"))
        max_ds = int(self._p("gpr.max_dataset_size"))
        self.max_dataset_size: Optional[int] = None if max_ds <= 0 else max_ds
        self.use_filter = bool(self._p("gpr.use_filter"))
        self.take_threshold = float(self._p("gpr.take_threshold"))
        self.remove_threshold = float(self._p("gpr.remove_threshold"))
        self.gamma = float(self._p("gpr.gamma"))
        self.flat_threshold = float(self._p("gpr.flat_threshold"))

        # GP server config
        self.declare_parameter("gp_server.px4_instances", "0")
        self.declare_parameter("gp_server.observations_topic", "hedac/observations")
        self.declare_parameter("gp_server.publish_rate_hz", 1.0)
        self.declare_parameter("gp_server.mean_topic", "gp_server/mean")
        self.declare_parameter("gp_server.std_topic", "gp_server/std")
        self.declare_parameter("gp_server.dataset_topic", "gp_server/dataset")
        self.declare_parameter("gp_server.frame_id", "map")
        self.declare_parameter(
            "gp_server.combined_density_topic", "gp_server/combined_density"
        )

        raw_instances = str(self._p("gp_server.px4_instances"))
        fmu_prefixes = [
            _instance_to_prefix(int(x.strip()))
            for x in raw_instances.split(",")
            if x.strip()
        ]
        observations_topic_suffix = str(self._p("gp_server.observations_topic"))
        publish_rate_hz = float(self._p("gp_server.publish_rate_hz") or 1.0)
        self.mean_topic = str(self._p("gp_server.mean_topic"))
        self.std_topic = str(self._p("gp_server.std_topic"))
        self.dataset_topic = str(self._p("gp_server.dataset_topic"))
        self.frame_id = str(self._p("gp_server.frame_id"))
        self.combined_density_topic = str(self._p("gp_server.combined_density_topic"))

        # Per-robot dataset snapshots (used for change-detection only)
        self.robot_datasets: Dict[int, np.ndarray] = {}
        # Persistent accumulated dataset across all robots
        self.server_dataset: Optional[np.ndarray] = None
        self._new_data_arrived = False
        self._last_fit_tick = 0
        self._tick = 0
        self.gp_mean: Optional[np.ndarray] = None
        self.gp_std: Optional[np.ndarray] = None
        self.gp_std_normalized: Optional[np.ndarray] = None
        self.gp_combined: Optional[np.ndarray] = None

        # QoS matching PX4 topics
        obs_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribe to each robot's observations topic
        for idx, prefix in enumerate(fmu_prefixes):
            prefix = prefix.strip().rstrip("/")
            topic = f"{prefix}/{observations_topic_suffix.strip('/')}"
            robot_id = idx
            self.create_subscription(
                Float32MultiArray,
                topic,
                lambda msg, rid=robot_id: self._observations_callback(msg, rid),
                obs_qos,
            )
            self.get_logger().info(
                f"Subscribed to robot {robot_id} observations on {topic}"
            )

        # Publishers
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.mean_publisher = self.create_publisher(
            OccupancyGrid, self.mean_topic, pub_qos
        )
        self.std_publisher = self.create_publisher(
            OccupancyGrid, self.std_topic, pub_qos
        )
        self.combined_density_publisher = self.create_publisher(
            OccupancyGrid, self.combined_density_topic, pub_qos
        )
        # self.dataset_publisher = self.create_publisher(Path, self.dataset_topic, 1)

        # Timer
        self.timer = self.create_timer(
            1.0 / publish_rate_hz, self._gp_update_and_publish
        )

        self.get_logger().info(
            f"GP server started: map={self.map_array.shape} "
            f"robots={len(fmu_prefixes)} rate={publish_rate_hz:.1f}Hz"
        )

    def _p(self, name: str):
        """Get parameter value by name."""
        return self.get_parameter(name).value

    def _observations_callback(self, msg: Float32MultiArray, robot_id: int) -> None:
        data = np.array(msg.data, dtype=float)
        if data.size == 0 or data.size % 3 != 0:
            self.get_logger().warn(
                f"Robot {robot_id}: invalid observations message size={data.size} (expected N*3)"
            )
            return
        observations = data.reshape(-1, 3)
        # Uncertainty filtering with current GP std map (optional)
        if self.use_filter and self.gp_std_normalized is not None:
            observations = self._filter_by_uncertainty(observations)
        # Check if new data is different from existing for this robot (simple check)
        prev = self.robot_datasets.get(robot_id)
        if prev is not None and np.array_equal(observations, prev):
            return  # No change
        self.robot_datasets[robot_id] = observations
        # Merge new observations into the persistent server dataset
        if self.server_dataset is None:
            self.server_dataset = observations.copy()
        else:
            self.server_dataset = np.vstack([self.server_dataset, observations])
        self._new_data_arrived = True

    def _gp_update_and_publish(self) -> None:
        self._tick += 1

        # Use persistent server dataset
        if (
            self.server_dataset is None
            or self.server_dataset.shape[0] < self.min_samples
        ):
            self.get_logger().info(
                f"GP fit skipped: not enough total samples across all robots "
            )
            return

        combined = self.server_dataset.copy()

        # Republish last result if no new data
        if not self._new_data_arrived:
            if self.gp_mean is not None:
                self._publish_maps(combined)
            return

        # Only refit at fit_interval ticks
        ticks_since_fit = self._tick - self._last_fit_tick
        if ticks_since_fit < self.fit_interval and self.gp_mean is not None:
            self._publish_maps(combined)
            return

        # Deduplicate by rounded integer coordinates (keep last occurrence)
        rounded = np.round(combined[:, :2]).astype(int)
        # np.unique returns first unique; we want last — reverse, unique, reverse back
        rev = combined[::-1]
        rev_rounded = rounded[::-1]
        _, unique_indices = np.unique(rev_rounded, axis=0, return_index=True)
        combined = rev[np.sort(unique_indices)]

        # Apply uncertainty filter if available
        # if self.use_filter and self.gp_std_normalized is not None:
        #     combined = self._filter_by_uncertainty(combined)

        # Fit GP with full deduplicated combined (may temporarily exceed max_dataset_size)
        try:
            self.gpr_model.fit(combined[:, :2], combined[:, 2])
            y_pred, y_std = self.gpr_model.predict(self.grid_points, return_std=True)
        except Exception as exc:
            self.get_logger().warn(f"GP fit/predict failed: {exc}")
            return

        self.gp_mean = y_pred.reshape(self.map_array.shape)
        self.gp_std = y_std.reshape(self.map_array.shape)
        self.gp_std_normalized = min_max_normalize(self.gp_std)

        mean_norm = min_max_normalize(np.maximum(self.gp_mean, 0))
        std_norm = np.maximum(self.gp_std_normalized, 0)
        gp_combined_raw = mean_norm + self.gamma * std_norm
        gp_combined_raw = np.where(
            gp_combined_raw < self.flat_threshold, 0.0, gp_combined_raw
        )
        self.gp_combined = min_max_normalize(gp_combined_raw)

        # Cap dataset size: keep most informative samples (highest |observed − GP_predicted|)
        if (
            self.max_dataset_size is not None
            and combined.shape[0] > self.max_dataset_size
        ):
            y_hat = self.gpr_model.predict(combined[:, :2])
            residuals = np.abs(combined[:, 2] - y_hat)
            keep = np.argsort(residuals)[::-1][: self.max_dataset_size]
            combined = combined[np.sort(keep)]  # restore temporal order
        elif self.max_dataset_size is not None:
            combined = combined[-self.max_dataset_size :]

        # Persist pruned dataset so future merges start from this pruned state
        self.server_dataset = combined
        self._new_data_arrived = False
        self._last_fit_tick = self._tick

        self.get_logger().info(f"GP fit: n_obs={combined.shape[0]} tick={self._tick}")

        self._publish_maps(combined)

    def _filter_by_uncertainty(self, observations: np.ndarray) -> np.ndarray:
        if self.gp_std_normalized is None or observations.size == 0:
            return observations
        std_vals = self._sample_map_at_points(
            self.gp_std_normalized, observations[:, :2]
        )
        keep = std_vals > float(self.take_threshold)
        filtered = observations[keep]
        # If nothing passes filter, return all (avoid empty dataset on startup)
        return filtered if filtered.shape[0] > 0 else observations

    def _sample_map_at_points(
        self, map_values: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        """Nearest-neighbour sampling of a 2D map at (x, y) float points."""
        h, w = map_values.shape
        xs = np.clip(np.round(points[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(points[:, 1]).astype(int), 0, h - 1)
        return map_values[ys, xs]

    def _make_occupancy_grid(self, data_map: np.ndarray, stamp) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = stamp
        msg.info.map_load_time = stamp
        msg.info.resolution = float(self.resolution)
        msg.info.width = int(self.map_array.shape[1])
        msg.info.height = int(self.map_array.shape[0])
        msg.info.origin.orientation.w = 1.0

        normalized = min_max_normalize(np.nan_to_num(data_map, copy=False))
        occ = np.round(normalized * 100.0).astype(np.int8)
        occ[self.map_array == 1] = -1
        msg.data = occ.flatten().tolist()
        return msg

    def _publish_maps(self, combined: np.ndarray) -> None:
        if self.gp_mean is None or self.gp_std is None:
            return

        now = self.get_clock().now().to_msg()

        self.mean_publisher.publish(self._make_occupancy_grid(self.gp_mean, now))
        self.std_publisher.publish(self._make_occupancy_grid(self.gp_std, now))

        if self.gp_combined is not None:
            self.combined_density_publisher.publish(
                self._make_occupancy_grid(self.gp_combined, now)
            )

        # # Publish combined dataset as Path for Rviz
        # path_msg = Path()
        # path_msg.header.frame_id = self.frame_id
        # path_msg.header.stamp = now
        # for x, y in combined[:, :2]:
        #     pose = PoseStamped()
        #     pose.header.frame_id = self.frame_id
        #     pose.header.stamp = now
        #     pose.pose.position.x = float(x)
        #     pose.pose.position.y = float(y)
        #     pose.pose.position.z = 0.0
        #     pose.pose.orientation.w = 1.0
        #     path_msg.poses.append(pose)
        # self.dataset_publisher.publish(path_msg)


def main(args=None) -> None:
    node: Optional[GPServerNode] = None
    try:
        rclpy.init(args=args)
        node = GPServerNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
