#!/usr/bin/env python3
"""Non-blocking matplotlib visualizer: GP combined density + per-robot trajectories."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray


class HEDACMatplotlibVisualizer(Node):
    """Subscribes to GP combined density and per-robot positions; renders single panel."""

    def __init__(self) -> None:
        super().__init__("hedac_matplotlib_visualizer")

        self.declare_parameter("num_robots", 1)
        self.declare_parameter("target_topic", "gp_server/combined_density")
        # Explicit comma-separated instance list, e.g. "1,2,3".
        # When set, overrides num_robots for prefix computation.
        # When empty, falls back to num_robots with offset 0 (legacy behaviour).
        self.declare_parameter("px4_instances", "")

        n = int(self.get_parameter("num_robots").value or 1)
        raw_instances = str(self.get_parameter("px4_instances").value or "").strip()

        if raw_instances:
            instances = sorted(
                int(x.strip()) for x in raw_instances.split(",") if x.strip()
            )
        else:
            instances = list(range(n))

        self._instances = instances
        self._latest_grid: Optional[OccupancyGrid] = None
        self._paths: list[list[tuple[float, float]]] = [[] for _ in instances]

        target_topic = self.get_parameter("target_topic").value

        self.create_subscription(
            OccupancyGrid,
            target_topic,
            lambda msg: setattr(self, "_latest_grid", msg),
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )

        def _make_pos_cb(k: int):
            def cb(msg: Float32MultiArray) -> None:
                if len(msg.data) < 2:
                    return
                north, east = float(msg.data[0]), float(msg.data[1])
                self._paths[k].append((east, north))  # (East_map, North_map) for plot

            return cb

        for seq_idx, inst in enumerate(instances):
            fmu_prefix = "" if inst == 0 else f"/px4_{inst}"
            topic = f"{fmu_prefix}/hedac/map_position"
            if not topic.startswith("/"):
                topic = "/" + topic
            self.create_subscription(
                Float32MultiArray,
                topic,
                _make_pos_cb(seq_idx),
                10,
            )

        self.get_logger().info(
            f"Matplotlib visualizer: instances={instances}, GP topic={target_topic}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HEDACMatplotlibVisualizer()
    instances = node._instances
    n = len(instances)

    plt.ion()
    figure, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.set_title("GP Combined Goal Density + VTOL Trajectories")
    ax.set_xlabel("East (y) [m]")
    ax.set_ylabel("North (x) [m]")

    density_im = None
    colorbar = None
    axes_initialized = False

    path_lines = []
    for inst in instances:
        label = f"px4_{inst}" if inst != 0 else "px4 (instance 0)"
        (line,) = ax.plot([], [], linewidth=2, label=label)
        path_lines.append(line)
    ax.legend(loc="upper right")

    current_pos_scatters = [
        ax.scatter(
            [],
            [],
            marker="o",
            s=100,
            label=f"px4_{inst} current" if inst != 0 else "px4 current",
        )
        for inst in instances
    ]

    try:
        while rclpy.ok() and plt.fignum_exists(figure.number):
            rclpy.spin_once(node, timeout_sec=0.01)

            grid_msg = node._latest_grid

            if (
                grid_msg is not None
                and grid_msg.info.width > 0
                and grid_msg.info.height > 0
            ):
                grid = np.array(grid_msg.data, dtype=float).reshape(
                    int(grid_msg.info.height), int(grid_msg.info.width)
                )
                grid[grid < 0] = np.nan
                # NED: x=North, y=East. Plot East on X-axis, North on Y-axis.
                grid = grid.T
                if density_im is None:
                    density_im = ax.imshow(
                        grid,
                        origin="lower",
                        cmap="magma",
                        vmin=0.0,
                        vmax=100.0,
                    )
                    colorbar = figure.colorbar(
                        density_im, ax=ax, fraction=0.046, pad=0.04
                    )
                else:
                    density_im.set_data(grid)

                if not axes_initialized:
                    east_extent = int(grid_msg.info.height)
                    north_extent = int(grid_msg.info.width)
                    ax.set_aspect("equal", adjustable="box")
                    ax.set_xlim(0, east_extent)
                    ax.set_ylim(0, north_extent)
                    axes_initialized = True

            for i, line in enumerate(path_lines):
                path = node._paths[i]
                if path:
                    line.set_data([e for e, _n in path], [_n for e, _n in path])

            # Add point markers for current robot position
            for i, _line in enumerate(path_lines):
                path = node._paths[i]
                if path:
                    current_pos = path[-1]
                    current_pos_scatters[i].set_offsets([current_pos])
                else:
                    current_pos_scatters[i].set_offsets(np.empty((0, 2)))

            if colorbar is not None and density_im is not None:
                colorbar.update_normal(density_im)

            figure.canvas.draw_idle()
            plt.pause(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
