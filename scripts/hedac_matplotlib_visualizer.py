#!/usr/bin/env python3
"""Non-blocking matplotlib visualizer for HEDAC ROS2 debug topics."""

import threading
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node


class HEDACMatplotlibVisualizer(Node):
    """Subscribes to debug topics and renders density + trajectory."""

    def __init__(self) -> None:
        super().__init__("hedac_matplotlib_visualizer")

        self.declare_parameter("fmu_prefix", "")
        self.declare_parameter("viz_topic_prefix", "hedac/debug")

        self.fmu_prefix = str(self.get_parameter("fmu_prefix").value or "")
        topic_prefix = str(self.get_parameter("viz_topic_prefix").value or "hedac/debug").strip("/")
        if not topic_prefix:
            topic_prefix = "hedac/debug"

        self._latest_grid: Optional[OccupancyGrid] = None
        self._latest_path: Optional[Path] = None
        self._latest_pose: Optional[PoseStamped] = None
        self._lock = threading.Lock()

        self.create_subscription(
            OccupancyGrid,
            self._topic(f"{topic_prefix}/combined_density"),
            self._grid_cb,
            1,
        )
        self.create_subscription(
            Path,
            self._topic(f"{topic_prefix}/path"),
            self._path_cb,
            1,
        )
        self.create_subscription(
            PoseStamped,
            self._topic(f"{topic_prefix}/pose"),
            self._pose_cb,
            1,
        )

        self.get_logger().info(
            "Matplotlib visualizer listening on "
            f"grid={self._topic(f'{topic_prefix}/combined_density')} "
            f"path={self._topic(f'{topic_prefix}/path')} "
            f"pose={self._topic(f'{topic_prefix}/pose')}"
        )

    def _topic(self, topic_name: str) -> str:
        topic = topic_name.strip()
        if not topic.startswith("/"):
            topic = "/" + topic

        prefix = self.fmu_prefix.strip()
        if not prefix:
            return topic
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        return f"{prefix}{topic}"

    def _grid_cb(self, msg: OccupancyGrid) -> None:
        with self._lock:
            self._latest_grid = msg

    def _path_cb(self, msg: Path) -> None:
        with self._lock:
            self._latest_path = msg

    def _pose_cb(self, msg: PoseStamped) -> None:
        with self._lock:
            self._latest_pose = msg

    def snapshot(self) -> tuple[Optional[OccupancyGrid], Optional[Path], Optional[PoseStamped]]:
        with self._lock:
            return self._latest_grid, self._latest_path, self._latest_pose


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HEDACMatplotlibVisualizer()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    plt.ion()
    figure, axis = plt.subplots(figsize=(8, 8))
    axis.set_title("HEDAC Virtual Agent Debug")
    axis.set_xlabel("x")
    axis.set_ylabel("y")

    density_im = None
    (path_line,) = axis.plot([], [], color="cyan", linewidth=1.5, label="Trajectory")
    pose_scatter = axis.scatter([], [], c="red", s=30, label="Current Pose")
    axis.legend(loc="upper right")

    try:
        while rclpy.ok():
            grid_msg, path_msg, pose_msg = node.snapshot()

            if grid_msg is not None and grid_msg.info.width > 0 and grid_msg.info.height > 0:
                grid = np.array(grid_msg.data, dtype=float).reshape(
                    int(grid_msg.info.height), int(grid_msg.info.width)
                )
                grid[grid < 0] = np.nan
                if density_im is None:
                    density_im = axis.imshow(
                        grid,
                        origin="lower",
                        cmap="viridis",
                        vmin=0.0,
                        vmax=100.0,
                    )
                    figure.colorbar(density_im, ax=axis, fraction=0.046, pad=0.04)
                else:
                    density_im.set_data(grid)

            if path_msg is not None and path_msg.poses:
                xs = [pose.pose.position.x for pose in path_msg.poses]
                ys = [pose.pose.position.y for pose in path_msg.poses]
                path_line.set_data(xs, ys)

            if pose_msg is not None:
                pose_scatter.set_offsets(
                    np.array([[pose_msg.pose.position.x, pose_msg.pose.position.y]])
                )

            figure.canvas.draw_idle()
            plt.pause(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
