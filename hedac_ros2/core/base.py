import os
from typing import Optional, Tuple

import numpy as np


class MapLoader:
    """
    Flexible map loader that handles both obstacle-free and provided maps.

    Maps should be numpy arrays where:
    - 0 represents free space
    - 1 represents occupied/obstacle
    """

    def __init__(
        self,
        map_path: Optional[str] = None,
        size: Tuple[int, int] = (50, 50),
        resolution: float = 1.0,
    ):
        """
        Initialize map loader.

        Args:
            map_path: Path to .npy file containing map (optional)
            size: Size of map if creating obstacle-free (height, width)
            resolution: Spatial resolution of each cell
        """
        self.map_path = map_path
        self.size = size
        self.resolution = resolution
        self.map = None
        self.free_cells = None

    def load(self) -> np.ndarray:
        """
        Load or create map.

        Returns:
            numpy array with shape (height, width) containing 0s (free) and 1s (occupied)
        """
        if self.map_path is not None:
            # Load existing map
            self.map = np.load(self.map_path)
            # Ensure binary map (0 and 1 only)
            self.map = (self.map > 0).astype(np.int32)
        else:
            # Create obstacle-free map
            self.map = np.zeros(self.size, dtype=np.int32)

        # Cache free cells
        self.free_cells = np.array(np.where(self.map == 0)).T

        return self.map

    def get_free_cells(self) -> np.ndarray:
        """Get coordinates of free cells."""
        if self.free_cells is None:
            self.load()
        return self.free_cells

    @property
    def shape(self) -> Tuple[int, int]:
        """Get map shape (height, width)."""
        if self.map is None:
            self.load()
        return self.map.shape

    @property
    def area(self) -> float:
        """Get total free area."""
        if self.map is None:
            self.load()
        free_count = np.sum(self.map == 0)
        return free_count * self.resolution * self.resolution