# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Package Is

HEDAC (Heat Equation Driven Area Coverage) — a multi-agent ergodic coverage algorithm integrated with ROS 2 and PX4 SITL. Agents follow the gradient of a heat field (driven by a target goal density) to ergodically cover an area. Optionally uses a centralized GP posterior to combine exploration (uncertainty) and exploitation (mean estimate) into the goal density.

## Common Commands

```sh
# Install dependencies (host-side, uv-managed)
uv sync

# Run standalone simulation
uv run python examples/run_hedac.py --config configs/default_params.yaml
uv run python examples/run_hedac.py --config configs/sitl_px4_params.yaml --no-plot

# Run GP single-robot debug example
uv run python examples/run_gp_single_robot.py --config configs/default_params.yaml

# Lint
uv run ruff check .

# Format
uv run ruff format .

# Tests (when added)
uv run pytest

# Build ROS 2 package (from ws/ root, with ROS 2 sourced)
colcon build --packages-select hedac_ros2 --symlink-install

# Launch ROS 2 node (PX4 SITL integration)
ros2 launch hedac_ros2 hedac_px4.launch.py

# Override config file at launch time
ros2 launch hedac_ros2 hedac_px4.launch.py hedac_config_path:=/abs/path/to/config.yaml

# Run standalone matplotlib visualizer (subscribes to debug topics)
ros2 run hedac_ros2 hedac_matplotlib_visualizer
```

## Code Architecture

### Package layout

```
hedac/
├── hedac_ros2/          # ROS 2 Python package (ament_cmake + ament_cmake_python)
│   ├── core/
│   │   ├── base.py      # HEDACParams (YAML loader), MapLoader, compute_ergodic_metric
│   │   └── hedac.py     # HEDACAlgorithm — main step logic, GP posterior, heat field update
│   ├── models/
│   │   └── agents.py    # VirtualAgent (used by ROS 2 bridge, no dynamics)
│   └── utils/
│       ├── math_utils.py    # update_heat, calculate_gradient, bilinear_interpolate, etc.
│       └── visualize_gp.py  # GP debug 4-panel visualization
├── scripts/             # ROS 2 executables (installed by CMakeLists.txt)
│   ├── __init__.py      # hedac_px4_node main logic
│   ├── hedac_px4_node.py     → installed as hedac_px4_node
│   ├── hedac_matplotlib_visualizer.py → installed as hedac_matplotlib_visualizer
│   └── gp_server.py     # GP ROS 2 server node (WIP / multi-robot)
├── config/
│   └── hedac_px4_params.yaml   # Installed config; used by launch file
├── launch/
│   └── hedac_px4.launch.py
├── examples/            # CLI entry points for standalone simulation
├── configs/             # YAML config profiles (default_params, sitl_px4_params, ...)
├── maps/                # .npy map files (0=free, 1=obstacle)
└── pyproject.toml       # uv-managed deps (numpy, scipy, numba, scikit-learn, ...)
```

### ROS 2 node (`hedac_px4_node`)

- Subscribes: `{fmu_prefix}/fmu/out/vehicle_local_position` → receives real drone position
- Publishes: `command` as `Float32MultiArray [vx, vy, 1]` → consumed by `px4_state_machine`
- Optional debug publishers under `ros.viz_topic_prefix` (heat field, goal density, trajectory, observations) when `ros.viz_enabled: true`
- All config is loaded from a YAML file passed via ROS parameter `hedac_config_path`

### Algorithm flow (per control step)

1. Receive drone pose → map-space coordinates via `px4_anchor_xy` offset and `resolution`
2. `VirtualAgent.update_pose(x, y, heading)` → updates history
3. If GP enabled: agent senses environment → GP fits posterior → combined goal density updated
4. `HEDACAlgorithm` heat-equation step: update heat source, diffuse, compute gradient at agent position
5. Publish velocity command clamped to `max_velocity`

### Configuration

Configs live in YAML. Load via `HEDACParams.from_yaml(path)`. Access nested values with `params.get("section.key", default)` or direct attribute access for top-level params.

Key sections: `simulation`, `heat_equation`, `agents`, `gpr`, `map`, `goal_density`, `ros`.

When adding a new config key: update the YAML file, `HEDACParams.__init__` in `hedac_ros2/core/base.py`, and `YAML_CONFIG_GUIDE.md`.

### Numerical conventions

- Map arrays are `(height, width)`, `0 = free`, `1 = obstacle`
- Agent positions are `[x, y]` floats; `free_cells` from `np.where(map == 0)` return `(y, x)` — convert carefully when indexing
- Normalize probability arrays with `normalize_to_pdf` or sum-based normalization with `+ 1e-10` for stability
- `nb_var = 2` (2D space); grid dimensions set via `params.update_from_map(map.shape)` after map load

### Multi-robot extension (WIP)

`scripts/gp_server.py` is a planned centralized GP ROS 2 node for multi-robot scenarios. Not yet wired into the launch file.
