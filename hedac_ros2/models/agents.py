"""Agent models for HEDAC."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray


class VirtualAgent:
    """Minimal agent implementation needed by HEDAC ROS2 bridge."""

    def __init__(
        self,
        x0: NDArray[np.float64],
        theta0: float,
        agent_id: int = 0,
        observations_range: int = 10,
        observations_count: int = 10,
        sens_range: float = 10.0,
    ) -> None:
        self.id = int(agent_id)
        self.position = np.array(x0, dtype=float)
        self.heading = float(theta0)

        self.sens_range = float(sens_range)
        self._observations_count = int(observations_count)
        self._observations_range = float(observations_range)

        self.position_history = [self.position.copy()]
        self.heading_history = [self.heading]
        self.observations_history: NDArray[np.float64] = np.empty((0, 2), dtype=float)
        self.all_observations: NDArray[np.float64] = np.empty((0, 3), dtype=float)

    @property
    def theta(self) -> float:
        return self.heading

    @property
    def x_hist(self) -> NDArray[np.float64]:
        return np.array(self.position_history)

    @property
    def observations_count(self) -> int:
        return self._observations_count

    @property
    def observations_range(self) -> float:
        return self._observations_range

    def update_pose(
        self,
        x: float,
        y: float,
        heading: float,
        max_history: Optional[int] = None,
    ) -> None:
        """Update proxy pose and append history for visualization."""
        self.position = np.array([x, y], dtype=float)
        self.heading = float(heading)
        self.position_history.append(self.position.copy())
        self.heading_history.append(self.heading)

        if max_history is not None and max_history > 0:
            if len(self.position_history) > max_history:
                self.position_history = self.position_history[-max_history:]
            if len(self.heading_history) > max_history:
                self.heading_history = self.heading_history[-max_history:]

    def sense_environment_gp(
        self,
        true_density_map: NDArray[np.float64],
        noise_std: float = 0.05,
        n_samples: Optional[int] = None,
        max_resample: int = 50,
    ) -> NDArray[np.float64]:
        if n_samples is None:
            n_samples = self._observations_count

        height, width = true_density_map.shape
        angles = np.linspace(0.0, 2.0 * np.pi, int(n_samples), endpoint=False)
        distances = self._observations_range * np.sqrt(
            np.random.uniform(0.0, 1.0, size=int(n_samples))
        )

        observations = []
        for angle, dist in zip(angles, distances):
            sample_x = float(self.position[0] + dist * np.cos(angle))
            sample_y = float(self.position[1] + dist * np.sin(angle))

            attempts = 0
            while (
                (sample_x < 0.0 or sample_x >= width or sample_y < 0.0 or sample_y >= height)
                and attempts < max_resample
            ):
                dist = float(self._observations_range * np.sqrt(np.random.uniform(0.0, 1.0)))
                sample_x = float(self.position[0] + dist * np.cos(angle))
                sample_y = float(self.position[1] + dist * np.sin(angle))
                attempts += 1

            sample_x = float(np.clip(sample_x, 0.0, width - 1))
            sample_y = float(np.clip(sample_y, 0.0, height - 1))

            base_val = float(true_density_map[int(round(sample_y)), int(round(sample_x))])
            noisy_val = base_val + float(np.random.normal(0.0, noise_std))
            observations.append([sample_x, sample_y, noisy_val])

        observation_array = np.array(observations, dtype=float)
        if observation_array.size > 0:
            self.all_observations = np.vstack((self.all_observations, observation_array))
            self.observations_history = np.vstack((self.observations_history, observation_array[:, :2]))

        return observation_array
