"""
Baseline models for benchmarking ML system performance.

This module implements simple, interpretable baselines that serve as
performance floors for more complex models. Following ML best practices,
we always compare against multiple baselines before deploying sophisticated models.
"""

from .naive_baselines import (
    LastGapBaseline,
    MedianGapBaseline,
    MovingAverageBaseline,
    GlobalMedianBaseline,
)
from .statistical_baselines import ExponentialSmoothingBaseline
from .benchmark import BaselineComparator

__all__ = [
    "LastGapBaseline",
    "MedianGapBaseline",
    "MovingAverageBaseline",
    "GlobalMedianBaseline",
    "ExponentialSmoothingBaseline",
    "BaselineComparator",
]
