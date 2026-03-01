"""
HEDAC: Heat Equation Driven Area Coverage

A cleaned implementation of the HEDAC algorithm for multi-agent ergodic control.
"""

from .base import MapLoader
from .hedac import HEDACAlgorithm

__all__ = [
    "MapLoader",
    "HEDACAlgorithm",
]
