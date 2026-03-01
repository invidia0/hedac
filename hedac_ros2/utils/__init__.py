"""
HEDAC utilities.
"""

from .math_utils import (
    normalize_to_pdf,
    min_max_normalize,
    update_heat,
    update_heat_optimized,
    create_agent_block,
    clamp_kernel_1d,
    calculate_gradient,
    compute_gradient_direction,
    create_gaussian_goal_density,
    init_fov,
    rotate_and_translate,
    compute_ergodic_metric,
)

__all__ = [
    "normalize_to_pdf",
    "min_max_normalize",
    "update_heat",
    "update_heat_optimized",
    "create_agent_block",
    "clamp_kernel_1d",
    "calculate_gradient",
    "compute_gradient_direction",
    "create_gaussian_goal_density",
    "init_fov",
    "rotate_and_translate",
    "compute_ergodic_metric",
]
