"""Main HEDAC algorithm implementation."""

from typing import List, Optional, Tuple, cast

import numpy as np

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C

from ..core.base import HEDACParams, MapLoader, compute_ergodic_metric
from ..utils.math_utils import (
    calculate_gradient,
    bilinear_interpolate,
    clamp_kernel_1d,
    create_agent_block,
    min_max_normalize,
    normalize_to_pdf,
    update_heat,
)
from ..models.agents import VirtualAgent


class HEDACAlgorithm:
    """
    Heat Equation Driven Area Coverage (HEDAC) algorithm.

    This implements the standard HEDAC algorithm where agents follow the gradient
    of a heat field to achieve ergodic coverage of a target distribution.
    """

    def __init__(
        self, params: HEDACParams, map_loader: MapLoader, goal_density: np.ndarray
    ):
        """
        Initialize HEDAC algorithm.

        Args:
            params: HEDAC parameters
            map_loader: Map loader instance
            goal_density: Target distribution to cover (should be normalized)
        """
        self.params = params
        self.map_loader = map_loader
        self.map = map_loader.load()
        # map is (H, W); agent positions are (x, y)
        self.width = self.map.shape[1]
        self.height = self.map.shape[0]
        self.goal_density = goal_density
        self.current_goal_density = self.goal_density.copy()

        # Update params with actual map dimensions
        params.update_from_map(self.map.shape)

        # Initialize heat field
        self.heat_field = np.zeros_like(self.map, dtype=float)

        # Coverage tracking
        self.coverage_density = np.zeros_like(self.map, dtype=float)
        self.local_cooling = np.zeros_like(self.map, dtype=float)

        # Create agent coverage block
        self.coverage_block = create_agent_block(
            params.nb_var, params.min_kernel_val, params.agent_radius
        )
        self.kernel_size = self.coverage_block.shape[0]
        self.half_kernel = self.kernel_size // 2

        self.kernel = (
            C(1.0, constant_value_bounds=(1e-3, 1e3))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-3, 1e3))  # space
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 1e1))
        )

        self.gpr_model = GaussianProcessRegressor(
            kernel=self.kernel,
            alpha=1e-5,
            normalize_y=False,
            n_restarts_optimizer=1,
        )

        # GP dataset and predictions
        self.dataset = np.empty((0, 3), dtype=float)
        self.all_observations = np.empty((0, 3), dtype=float)
        self.gp_mean: Optional[np.ndarray] = None
        self.gp_std: Optional[np.ndarray] = None
        self.gp_std_normalized: Optional[np.ndarray] = None

        # Observation settings
        self.obs_noise_std = float(params.get("gpr.obs_noise_std", 0.1) or 0.1)
        self.obs_per_step = int(params.get("gpr.obs_per_step", 10) or 10)

        min_samples_default = self.obs_per_step
        self.min_samples = int(
            params.get("gpr.min_samples", min_samples_default) or min_samples_default
        )
        self.use_filter = bool(params.get("gpr.use_filter", True))
        self.take_threshold = float(params.get("gpr.take_threshold", 0.25) or 0.25)
        self.remove_threshold = float(params.get("gpr.remove_threshold", 0.15) or 0.15)
        max_dataset_size = params.get("gpr.max_dataset_size", None)
        self.max_dataset_size = (
            int(max_dataset_size) if max_dataset_size is not None else None
        )
        self.combo_gamma = float(params.get("gpr.gamma", 0.5) or 0.5)

        # Hyperparameter optimization controls
        self.fit_interval = int(params.get("gpr.fit_interval", 10) or 10)
        self.last_gp_update_step = -1
        self.new_data_since_last_fit = False

        self.wall_avoidance_weight = float(
            params.get("agents.wall_avoidance_weight", 0.5) or 0.0
        )

        # Precompute grid points for GP prediction
        height, width = self.map.shape
        grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
        self.grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))

        # Normalize beta and local_cooling by the map area (as per original HEDAC paper)
        # This ensures proper scaling of the heat equation terms
        area = self.map_loader.area
        self._beta_normalized = params.beta / area if area > 0 else params.beta
        self._local_cooling_normalized = (
            params.local_cooling / area if area > 0 else params.local_cooling
        )

        # Metrics storage
        self.ergodic_metrics: List[float] = []

        # External control mode state (ROS/PX4 integration)
        self._external_agent: Optional[VirtualAgent] = None
        self._external_step_num: int = 0

        # Initialize heat field with normalized coverage
        self._init_heat_field()

    def _sample_map_at_points(
        self, map_values: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        """Sample a 2D map at (x, y) points using bilinear interpolation."""
        values = np.empty(points.shape[0], dtype=float)
        for idx, point in enumerate(points):
            values[idx] = bilinear_interpolate(map_values, point)
        return values

    def _filter_observations_by_uncertainty(
        self,
        new_observations: np.ndarray,
        std_map_normalized: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filter observations based on normalized uncertainty using instance settings.

        Returns:
            Updated dataset and filtered new observations.
        """
        if new_observations.size == 0:
            return self.dataset, new_observations

        filtered_new = new_observations

        if self.dataset.size == 0:
            self.dataset = new_observations.copy()
        else:
            new_std = self._sample_map_at_points(
                std_map_normalized, new_observations[:, :2]
            )
            keep_new = new_std > float(self.take_threshold)
            filtered_new = new_observations[keep_new]

            remove_threshold = (
                None if self.remove_threshold <= 0 else float(self.remove_threshold)
            )
            if remove_threshold is not None and self.dataset.size > 0:
                existing_std = self._sample_map_at_points(
                    std_map_normalized, self.dataset[:, :2]
                )
                keep_existing = existing_std > remove_threshold
                self.dataset = self.dataset[keep_existing]

            if filtered_new.size > 0:
                self.dataset = np.vstack((self.dataset, filtered_new))

        return self.dataset, filtered_new

    def _combine_mean_std_density(
        self,
        mean_map: np.ndarray,
        std_map: np.ndarray,
        gamma: float = 0.5,
        map_array: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Combine mean and std into a goal density map without final normalization."""
        mean_clipped = np.maximum(mean_map, 0)
        std_clipped = np.maximum(std_map, 0)
        # min-Max normalize
        mean_norm = min_max_normalize(mean_clipped)
        std_norm = min_max_normalize(std_clipped)

        combined = np.exp(mean_norm) + np.exp(std_norm) - 2
        combined = np.maximum(combined, 0)
        if map_array is not None:
            combined = combined * (map_array == 0)
        return min_max_normalize(combined)

    def _init_heat_field(self):
        """Initialize heat field from initial coverage."""
        # Start with uniform heat
        self.heat_field = np.ones_like(self.map, dtype=float)
        # Zero out obstacles
        self.heat_field[self.map == 1] = 0.0
        # Normalize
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

        # Add coverage
        # numpy arrays are indexed as [row, col] = [y, x]
        self.coverage_density[y_slice, x_slice] += self.coverage_block[
            y_start : y_start + y_num, x_start : x_start + x_num
        ]

        # # Add local cooling
        # self.local_cooling[y_slice, x_slice] += self.coverage_block[
        #     y_start : y_start + y_num, x_start : x_start + x_num
        # ]

    def compute_source_term(self) -> np.ndarray:
        """
        Compute source term for heat equation.

        Returns:
            Source term field
        """
        # Normalize coverage and goal density
        coverage_norm = normalize_to_pdf(self.coverage_density, self.map)
        goal_norm = (
            self.current_goal_density
            if self.current_goal_density is not None
            else self.goal_density
        )

        # Difference between goal and coverages
        diff = goal_norm - coverage_norm

        # Source is squared positive difference
        source = np.maximum(diff, 0) ** 2

        # Zero out obstacles
        source[self.map == 1] = 0.0

        # Normalize and scale by area
        area = self.map_loader.area
        source = normalize_to_pdf(source, self.map) * area

        return source

    def update_heat_field(self):
        """Update heat field using heat equation."""
        source = self.compute_source_term()

        # Normalize local cooling
        local_cooling_norm = normalize_to_pdf(self.local_cooling, self.map)
        local_cooling_norm *= self.map_loader.area

        # Enforce CFL stability for the explicit heat update
        cfl_safety = float(self.params.get("heat_equation.cfl_safety", 0.9) or 0.9)
        alpha = float(self.params.alpha)
        dx = float(self.params.dx)
        # Guard alpha to avoid division by zero; fall back to dt if alpha is zero
        dt_cfl = self.params.dt if alpha == 0 else cfl_safety * dx * dx / (4.0 * alpha)
        dt_heat = min(self.params.dt, dt_cfl)

        self.heat_field = update_heat(
            self.heat_field,
            source,
            self.map,
            local_cooling_norm,
            dt_heat,
            alpha,
            self.params.source_strength,
            self._beta_normalized,
            self._local_cooling_normalized,
            dx,
        ).astype(np.float32)

    def get_agent_gradient(self, agent: VirtualAgent) -> np.ndarray:
        """
        Get movement gradient for an agent.

        Args:
            agent: Agent to compute gradient for

        Returns:
            Gradient direction vector (normalized)
        """
        # Compute gradients from heat field
        # heat_field has shape (height, width) = (y, x)
        # np.gradient returns [d/d(row), d/d(col)] = [d/dy, d/dx]
        gradient_y, gradient_x = np.gradient(self.heat_field)

        # Normalize gradient fields globally (critical for stable agent movement)
        # This prevents the raw gradient magnitudes from dominating the movement
        grad_mag = np.sqrt(np.mean(gradient_x**2) + np.mean(gradient_y**2))
        if grad_mag > 1e-10:
            gradient_x = gradient_x / grad_mag
            gradient_y = gradient_y / grad_mag

        # Get the interpolated gradient at agent position with boundary handling
        gradient = calculate_gradient(
            gradient_x,
            gradient_y,
            agent.position,
            self.map,
            heading=agent.theta,
            wall_avoidance_weight=self.wall_avoidance_weight,
            kernel_radius=self.half_kernel,
        )

        # Normalize the final gradient direction
        norm = np.linalg.norm(gradient)
        if norm > 0:
            gradient /= norm

        return gradient

    def collect_observations(self, agents: List[VirtualAgent]) -> np.ndarray:
        """Collect noisy observations from a list of agents."""
        obs_list = []
        for agent in agents:
            obs = agent.sense_environment_gp(
                self.goal_density,
                noise_std=self.obs_noise_std,
                n_samples=self.obs_per_step,
            )
            if obs.size > 0:
                obs_list.append(obs)
        if not obs_list:
            return np.empty((0, 3), dtype=float)
        return np.vstack(obs_list)

    def update_gp(self, new_observations: np.ndarray, step_num: int = 0):
        """Update GP dataset and posterior estimates."""
        added_new_data = False
        if new_observations.size > 0:
            if self.all_observations.size == 0:
                self.all_observations = new_observations.copy()
            else:
                self.all_observations = np.vstack(
                    (self.all_observations, new_observations)
                )

        if new_observations.size > 0:
            if self.use_filter and self.gp_std_normalized is not None:
                self.dataset, filtered_new = self._filter_observations_by_uncertainty(
                    new_observations, self.gp_std_normalized
                )
                added_new_data = filtered_new.size > 0
            else:
                if self.dataset.size == 0:
                    self.dataset = new_observations.copy()
                else:
                    self.dataset = np.vstack((self.dataset, new_observations))
                added_new_data = True

        if added_new_data:
            if self.dataset.shape[0] > 0:
                rounded_positions = np.round(self.dataset[:, :2]).astype(int)
                _, unique_indices = np.unique(rounded_positions, axis=0, return_index=True)
                self.dataset = self.dataset[unique_indices]
            if (
                self.max_dataset_size is not None
                and self.dataset.shape[0] > self.max_dataset_size
            ):
                if self.gp_std_normalized is not None:
                    point_uncertainty = self._sample_map_at_points(
                        self.gp_std_normalized, self.dataset[:, :2]
                    )
                    keep_indices = np.argsort(point_uncertainty)[-self.max_dataset_size :]
                    keep_indices = np.sort(keep_indices)
                    self.dataset = self.dataset[keep_indices]
                else:
                    self.dataset = self.dataset[-self.max_dataset_size :]
            self.new_data_since_last_fit = True

        if self.dataset.shape[0] >= self.min_samples:
            should_run_update = (
                self.gp_mean is None
                or (
                    added_new_data
                    and (step_num - self.last_gp_update_step) >= self.fit_interval
                )
            )
            if should_run_update:
                x_train = self.dataset[:, :2]
                y_train = self.dataset[:, 2]

                if self.new_data_since_last_fit:
                    self.gpr_model.fit(x_train, y_train)
                    self.new_data_since_last_fit = False

                pred = self.gpr_model.predict(self.grid_points, return_std=True)
                y_pred, y_std = cast(Tuple[np.ndarray, np.ndarray], pred)

                gp_mean = y_pred.reshape(self.map.shape)
                gp_std = y_std.reshape(self.map.shape)
                self.gp_mean = gp_mean
                self.gp_std = gp_std
                self.gp_std_normalized = min_max_normalize(gp_std)
                self.current_goal_density = self._combine_mean_std_density(
                    gp_mean, gp_std, gamma=self.combo_gamma, map_array=self.map
                )
                self.last_gp_update_step = step_num
        else:
            self.gp_mean = None
            self.gp_std = None
            self.gp_std_normalized = None
            self.current_goal_density = self.goal_density
            self.last_gp_update_step = -1

    def _execute_step_core(self, agents: List[VirtualAgent], step_num: int = 0) -> float:
        """
        Execute one HEDAC update cycle without applying dynamics.

        This updates GP, coverage, heat field, and ergodic metrics for the provided
        agent states. Dynamics integration is handled by the caller.
        """
        # Collect observations and update GP
        new_observations = self.collect_observations(agents)
        self.update_gp(new_observations, step_num=step_num)

        # Reset local cooling
        self.local_cooling = np.zeros_like(self.map, dtype=float)

        # Update coverage from all agents
        for agent in agents:
            self.update_coverage(agent)

        # Update heat field
        self.update_heat_field()

        # Compute ergodic metric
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
        step_num: Optional[int] = None,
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

        # Keep the external state within map bounds.
        x = float(np.clip(pos[0], 0.0, float(self.map.shape[1] - 1)))
        y = float(np.clip(pos[1], 0.0, float(self.map.shape[0] - 1)))

        if self._external_agent is not None:
            agent = self._external_agent
        else:
            raise RuntimeError("External agent not initialized.")

        agent.position = np.array([x, y], dtype=float)
        if np.isfinite(heading):
            agent.heading = float(heading)

        active_step = (
            self._external_step_num if step_num is None else int(step_num)
        )
        self._execute_step_core([agent], step_num=active_step)

        gradient = self.get_agent_gradient(agent)
        v_target = gradient * self.params.max_dx

        if np.linalg.norm(gradient) > 1e-12:
            theta_target = float(np.arctan2(gradient[1], gradient[0]))
        else:
            theta_target = float(agent.heading)

        if step_num is None:
            self._external_step_num += 1

        return v_target, theta_target
