"""Main HEDAC algorithm implementation."""

from typing import List, Optional, Tuple

import numpy as np

from ..core import MapLoader
from ..utils import (
    calculate_gradient,
    clamp_kernel_1d,
    create_agent_block,
    normalize_to_pdf,
    update_heat,
    compute_ergodic_metric,
)
from ..models import VirtualAgent


class HEDACAlgorithm:
    """
    Heat Equation Driven Area Coverage (HEDAC) algorithm.

    This implements the standard HEDAC algorithm where agents follow the gradient
    of a heat field to achieve ergodic coverage of a target distribution.
    """

    def __init__(
        self,
        map_loader: MapLoader,
        goal_density: np.ndarray,
        *,
        dt: float = 0.1,
        alpha: float = 0.1,
        source_strength: float = 1.0,
        beta: float = 0.01,
        local_cooling: float = 0.1,
        cfl_safety: float = 0.9,
        max_velocity: float = 1.0,
        agent_radius: float = 0.5,
        min_kernel_val: float = 0.01,
        wall_avoidance_weight: float = 0.5,
        resolution: float = 1.0,
    ) -> None:
        """
        Initialize HEDAC algorithm.

        Args:
            map_loader: Map loader instance
            goal_density: Target distribution to cover (should be normalized)
            dt: Time step
            alpha: Heat diffusion coefficient
            source_strength: Source term scaling factor
            beta: Heat sink coefficient
            local_cooling: Local cooling coefficient
            cfl_safety: CFL stability safety factor
            max_velocity: Maximum agent velocity
            agent_radius: Agent coverage radius in cells
            min_kernel_val: Minimum kernel value for coverage block
            wall_avoidance_weight: Weight for wall avoidance in gradient
            resolution: Spatial resolution (meters per cell)
        """
        self.map_loader = map_loader
        self.map = map_loader.load()
        self.height, self.width = self.map.shape
        self.goal_density = goal_density

        self.dt = dt
        self.alpha = alpha
        self.source_strength = source_strength
        self.beta = beta
        self.cfl_safety = cfl_safety
        self.max_velocity = max_velocity
        self.agent_radius = agent_radius
        self.min_kernel_val = min_kernel_val
        self.wall_avoidance_weight = wall_avoidance_weight
        self.resolution = resolution
        self.dx = resolution

        # Normalize beta and local_cooling by the map area (as per original HEDAC paper)
        area = self.map_loader.area
        self._beta_normalized = beta / area if area > 0 else beta
        self._local_cooling_normalized = local_cooling / area if area > 0 else local_cooling

        # Initialize heat field and coverage tracking
        self.heat_field = np.zeros_like(self.map, dtype=float)
        self.coverage_density = np.zeros_like(self.map, dtype=float)
        self.local_cooling = np.zeros_like(self.map, dtype=float)

        # Create agent coverage block
        self.coverage_block = create_agent_block(2, min_kernel_val, agent_radius)
        self.kernel_size = self.coverage_block.shape[0]
        self.half_kernel = self.kernel_size // 2

        # Metrics storage
        self.ergodic_metrics: List[float] = []

        # External control mode state (ROS/PX4 integration)
        self._external_agent: Optional[VirtualAgent] = None

        self._init_heat_field()

    def _init_heat_field(self):
        """Initialize heat field from initial coverage."""
        self.heat_field = np.ones_like(self.map, dtype=float)
        self.heat_field[self.map == 1] = 0.0
        self.heat_field = normalize_to_pdf(self.heat_field, self.map)

    def update_coverage(self, agent: VirtualAgent):
        """
        Update coverage density from agent position.

        Args:
            agent: Agent to update coverage from
        """
        x, y = agent.position.astype(int)

        # Clamp kernel to grid boundaries
        x_slice, x_start, x_num = clamp_kernel_1d(x, 0, self.width, self.kernel_size)
        y_slice, y_start, y_num = clamp_kernel_1d(y, 0, self.height, self.kernel_size)

        # numpy arrays are indexed as [row, col] = [y, x]
        self.coverage_density[y_slice, x_slice] += self.coverage_block[
            y_start : y_start + y_num, x_start : x_start + x_num
        ]

    def compute_source_term(self) -> np.ndarray:
        """
        Compute source term for heat equation.

        Returns:
            Source term field
        """
        coverage_norm = normalize_to_pdf(self.coverage_density, self.map)
        goal_norm = normalize_to_pdf(self.goal_density, self.map)

        # Difference between goal and coverage
        diff = goal_norm - coverage_norm

        # Source is squared positive difference
        source = np.maximum(diff, 0) ** 2

        # Zero out obstacles
        source[self.map == 1] = 0.0

        # Normalize and scale by area
        area = self.map_loader.area
        source = normalize_to_pdf(source, self.map) * area

        return source
    
    def update_goal_density(self, new_goal_density: np.ndarray):
        """Update the goal density map."""
        if new_goal_density.shape != self.map.shape:
            raise ValueError("New goal density must have the same shape as the map.")
        self.goal_density = new_goal_density

    def update_heat_field(self):
        """Update heat field using heat equation."""
        source = self.compute_source_term()

        # Normalize local cooling
        local_cooling_norm = normalize_to_pdf(self.local_cooling, self.map)
        local_cooling_norm *= self.map_loader.area

        # Enforce CFL stability for the explicit heat update
        dt_cfl = (
            self.dt if self.alpha == 0
            else self.cfl_safety * self.dx * self.dx / (4.0 * self.alpha)
        )
        dt_heat = min(self.dt, dt_cfl)

        self.heat_field = update_heat(
            self.heat_field,
            source,
            self.map,
            local_cooling_norm,
            dt_heat,
            self.alpha,
            self.source_strength,
            self._beta_normalized,
            self._local_cooling_normalized,
            self.dx,
        ).astype(np.float32)

    def get_agent_gradient(self, agent: VirtualAgent) -> np.ndarray:
        """
        Get movement gradient for an agent.

        Args:
            agent: Agent to compute gradient for

        Returns:
            Gradient direction vector (normalized)
        """
        # heat_field has shape (height, width) = (y, x)
        # np.gradient returns [d/d(row), d/d(col)] = [d/dy, d/dx]
        gradient_y, gradient_x = np.gradient(self.heat_field)

        # Normalize gradient fields globally
        grad_mag = np.sqrt(np.mean(gradient_x**2) + np.mean(gradient_y**2))
        if grad_mag > 1e-10:
            gradient_x = gradient_x / grad_mag
            gradient_y = gradient_y / grad_mag

        gradient = calculate_gradient(
            gradient_x,
            gradient_y,
            agent.position,
            self.map,
            heading=agent.theta,
            wall_avoidance_weight=self.wall_avoidance_weight,
            kernel_radius=self.half_kernel,
        )

        norm = np.linalg.norm(gradient)
        if norm > 0:
            gradient /= norm

        return gradient

    def _execute_step_core(self, agents: List[VirtualAgent]) -> None:
        """
        Execute one HEDAC update cycle without applying dynamics.

        Updates coverage, heat field, and ergodic metrics for the provided agent states.
        Dynamics integration is handled by the caller.
        """
        self.local_cooling = np.zeros_like(self.map, dtype=float)

        for agent in agents:
            self.update_coverage(agent)

        self.update_heat_field()

        goal_density_norm = normalize_to_pdf(self.goal_density, self.map)
        erg_metric = compute_ergodic_metric(
            self.coverage_density, goal_density_norm, self.map
        )
        self.ergodic_metrics.append(erg_metric)

    def set_external_agent(self, agent: VirtualAgent) -> None:
        """Set the external pose proxy used by command computation."""
        self._external_agent = agent

    def compute_velocity_heading_command(
        self,
        position_xy: np.ndarray,
        heading: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute desired planar velocity and heading from an externally provided pose.

        This API is intended for ROS/PX4 integration where vehicle dynamics are
        handled by the simulator/autopilot and HEDAC only computes the control
        objective.

        Args:
            position_xy: Current position [x, y] in map coordinates.
            heading: Current heading in radians.
            step_num: Optional external step index. If not provided, an internal
                counter is used.

        Returns:
            Tuple (desired_velocity_xy, desired_heading_rad).
        """
        pos = np.asarray(position_xy, dtype=float).reshape(-1)
        if pos.shape[0] != 2:
            raise ValueError("position_xy must have shape (2,)")

        x = float(np.clip(pos[0], 0.0, float(self.map.shape[1] - 1)))
        y = float(np.clip(pos[1], 0.0, float(self.map.shape[0] - 1)))

        if self._external_agent is not None:
            agent = self._external_agent
        else:
            raise RuntimeError("External agent not initialized.")

        agent.position = np.array([x, y], dtype=float)
        if np.isfinite(heading):
            agent.heading = float(heading)

        self._execute_step_core([agent])

        gradient = self.get_agent_gradient(agent)
        v_target = gradient * self.max_velocity

        if np.linalg.norm(gradient) > 1e-12:
            theta_target = float(np.arctan2(gradient[1], gradient[0]))
        else:
            theta_target = float(agent.heading)

        return v_target, theta_target
