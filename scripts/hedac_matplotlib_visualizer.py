#!/usr/bin/env python3
"""Non-blocking matplotlib visualizer for HEDAC ROS2 debug topics."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node


class HEDACMatplotlibVisualizer(Node):
    """Subscribes to debug topics and renders a 2D VTOL digital twin."""

    def __init__(self) -> None:
        super().__init__("hedac_matplotlib_visualizer")

        self.declare_parameter("fmu_prefix", "")
        self.declare_parameter("viz_topic_prefix", "hedac/debug")

        self.fmu_prefix = str(self.get_parameter("fmu_prefix").value or "")
        topic_prefix = str(self.get_parameter("viz_topic_prefix").value or "hedac/debug").strip("/")
        if not topic_prefix:
            topic_prefix = "hedac/debug"

        self.goal_density_topic = self._topic(f"{topic_prefix}/goal_density")
        self.combined_density_topic = self._topic(f"{topic_prefix}/combined_density")
        self.coverage_density_topic = self._topic(f"{topic_prefix}/coverage_density")
        self.path_topic = self._topic(f"{topic_prefix}/path")
        self.observations_topic = self._topic(f"{topic_prefix}/observations")
        self.pose_topic = self._topic(f"{topic_prefix}/pose")

        self._latest_goal_grid: Optional[OccupancyGrid] = None
        self._latest_grid: Optional[OccupancyGrid] = None
        self._latest_coverage_grid: Optional[OccupancyGrid] = None
        self._latest_path: Optional[Path] = None
        self._latest_observations: Optional[Path] = None
        self._latest_pose: Optional[PoseStamped] = None

        self.create_subscription(
            OccupancyGrid,
            self.goal_density_topic,
            self._goal_grid_cb,
            1,
        )
        self.create_subscription(
            Path,
            self.path_topic,
            self._path_cb,
            1,
        )
        self.create_subscription(
            Path,
            self.observations_topic,
            lambda msg: setattr(self, "_latest_observations", msg),
            1,
        )
        self.create_subscription(
            PoseStamped,
            self.pose_topic,
            self._pose_cb,
            1,
        )
        self.create_subscription(
            OccupancyGrid,
            self.combined_density_topic,
            self._grid_cb,
            1,
        )
        self.create_subscription(
            OccupancyGrid,
            self.coverage_density_topic,
            self._coverage_grid_cb,
            1,
        )

        self.get_logger().info(
            "Matplotlib visualizer listening on "
            f"goal={self.goal_density_topic} "
            f"combined={self.combined_density_topic} "
            f"coverage={self.coverage_density_topic} "
            f"path={self.path_topic} "
            f"obs={self.observations_topic} "
            f"pose={self.pose_topic}"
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

    def _goal_grid_cb(self, msg: OccupancyGrid) -> None:
        self._latest_goal_grid = msg

    def _grid_cb(self, msg: OccupancyGrid) -> None:
        self._latest_grid = msg

    def _coverage_grid_cb(self, msg: OccupancyGrid) -> None:
        self._latest_coverage_grid = msg

    def _path_cb(self, msg: Path) -> None:
        self._latest_path = msg

    def _pose_cb(self, msg: PoseStamped) -> None:
        self._latest_pose = msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HEDACMatplotlibVisualizer()

    plt.ion()
    figure, (goal_axis, combined_axis, coverage_axis) = plt.subplots(1, 3, figsize=(18, 6))
    goal_axis.set_title("True Goal Density")
    goal_axis.set_xlabel("East (y)")
    goal_axis.set_ylabel("North (x)")
    combined_axis.set_title("Combined Goal Density")
    combined_axis.set_xlabel("East (y)")
    combined_axis.set_ylabel("North (x)")
    coverage_axis.set_title("Coverage Density")
    coverage_axis.set_xlabel("East (y)")
    coverage_axis.set_ylabel("North (x)")

    goal_density_im = None
    combined_density_im = None
    coverage_density_im = None
    goal_colorbar = None
    combined_colorbar = None
    coverage_colorbar = None
    axes_initialized = False

    (path_line,) = combined_axis.plot([], [], color="cyan", linewidth=1.5, label="Trajectory")
    pose_scatter = combined_axis.scatter([], [], c="red", s=30, label="Current VTOL")
    obs_scatter = combined_axis.scatter([], [], c="white", s=8, alpha=0.8, label="Observations")
    combined_axis.legend(loc="upper right")

    try:
        while rclpy.ok() and plt.fignum_exists(figure.number):
            rclpy.spin_once(node, timeout_sec=0.01)

            goal_grid_msg = node._latest_goal_grid
            grid_msg = node._latest_grid
            coverage_grid_msg = node._latest_coverage_grid
            path_msg = node._latest_path
            obs_msg = node._latest_observations
            pose_msg = node._latest_pose

            if goal_grid_msg is not None and goal_grid_msg.info.width > 0 and goal_grid_msg.info.height > 0:
                goal_grid = np.array(goal_grid_msg.data, dtype=float).reshape(
                    int(goal_grid_msg.info.height), int(goal_grid_msg.info.width)
                )
                goal_grid[goal_grid < 0] = np.nan
                # PX4 local position is NED: x=North, y=East. Plot East on X-axis, North on Y-axis.
                goal_grid = goal_grid.T
                if goal_density_im is None:
                    goal_density_im = goal_axis.imshow(
                        goal_grid,
                        origin="lower",
                        cmap="viridis",
                        vmin=0.0,
                        vmax=100.0,
                    )
                    goal_colorbar = figure.colorbar(
                        goal_density_im, ax=goal_axis, fraction=0.046, pad=0.04
                    )
                else:
                    goal_density_im.set_data(goal_grid)

            if grid_msg is not None and grid_msg.info.width > 0 and grid_msg.info.height > 0:
                grid = np.array(grid_msg.data, dtype=float).reshape(
                    int(grid_msg.info.height), int(grid_msg.info.width)
                )
                grid[grid < 0] = np.nan
                grid = grid.T
                if combined_density_im is None:
                    combined_density_im = combined_axis.imshow(
                        grid,
                        origin="lower",
                        cmap="magma",
                        vmin=0.0,
                        vmax=100.0,
                    )
                    combined_colorbar = figure.colorbar(
                        combined_density_im, ax=combined_axis, fraction=0.046, pad=0.04
                    )
                else:
                    combined_density_im.set_data(grid)

            if coverage_grid_msg is not None and coverage_grid_msg.info.width > 0 and coverage_grid_msg.info.height > 0:
                coverage_grid = np.array(coverage_grid_msg.data, dtype=float).reshape(
                    int(coverage_grid_msg.info.height), int(coverage_grid_msg.info.width)
                )
                coverage_grid[coverage_grid < 0] = np.nan
                coverage_grid = coverage_grid.T
                if coverage_density_im is None:
                    coverage_density_im = coverage_axis.imshow(
                        coverage_grid,
                        origin="lower",
                        cmap="cividis",
                        vmin=0.0,
                        vmax=100.0,
                    )
                    coverage_colorbar = figure.colorbar(
                        coverage_density_im, ax=coverage_axis, fraction=0.046, pad=0.04
                    )
                else:
                    coverage_density_im.set_data(coverage_grid)

            if not axes_initialized:
                init_grid_msg = None
                if grid_msg is not None and grid_msg.info.width > 0 and grid_msg.info.height > 0:
                    init_grid_msg = grid_msg
                elif coverage_grid_msg is not None and coverage_grid_msg.info.width > 0 and coverage_grid_msg.info.height > 0:
                    init_grid_msg = coverage_grid_msg
                elif goal_grid_msg is not None and goal_grid_msg.info.width > 0 and goal_grid_msg.info.height > 0:
                    init_grid_msg = goal_grid_msg

                if init_grid_msg is not None:
                    north_extent = int(init_grid_msg.info.width)
                    east_extent = int(init_grid_msg.info.height)
                    goal_axis.set_aspect("equal", adjustable="box")
                    combined_axis.set_aspect("equal", adjustable="box")
                    coverage_axis.set_aspect("equal", adjustable="box")
                    goal_axis.set_xlim(0, east_extent)
                    goal_axis.set_ylim(0, north_extent)
                    combined_axis.set_xlim(0, east_extent)
                    combined_axis.set_ylim(0, north_extent)
                    coverage_axis.set_xlim(0, east_extent)
                    coverage_axis.set_ylim(0, north_extent)
                    axes_initialized = True

            if path_msg is not None and path_msg.poses:
                xs = [pose.pose.position.y for pose in path_msg.poses]
                ys = [pose.pose.position.x for pose in path_msg.poses]
                path_line.set_data(xs, ys)

            if pose_msg is not None:
                pose_scatter.set_offsets(
                    np.array([[pose_msg.pose.position.y, pose_msg.pose.position.x]])
                )

            if obs_msg is not None and obs_msg.poses:
                obs_xs = [pose.pose.position.y for pose in obs_msg.poses]
                obs_ys = [pose.pose.position.x for pose in obs_msg.poses]
                obs_scatter.set_offsets(np.column_stack([obs_xs, obs_ys]))
            else:
                obs_scatter.set_offsets(np.empty((0, 2)))

            if goal_colorbar is not None:
                goal_colorbar.update_normal(goal_density_im)
            if combined_colorbar is not None:
                combined_colorbar.update_normal(combined_density_im)
            if coverage_colorbar is not None:
                coverage_colorbar.update_normal(coverage_density_im)

            figure.canvas.draw_idle()
            plt.pause(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
