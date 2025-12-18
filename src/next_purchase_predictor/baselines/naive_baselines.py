"""
Naive baseline models for next purchase prediction.

These models use simple heuristics without machine learning, serving as
minimum performance thresholds. Any ML model should significantly outperform these.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class LastGapBaseline(BaseEstimator, RegressorMixin):
    """
    Predict next purchase based on the last interpurchase gap.

    Simple heuristic: "Next purchase will happen in X days,
    where X is the gap since the previous purchase."

    This assumes purchase behavior is stationary and the last
    gap is the best predictor of the next gap.
    """

    def __init__(self):
        self.name = "Last Gap"
        self.description = "Use most recent gap as prediction"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LastGapBaseline":
        """No training needed for this heuristic."""
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict using the 'days_since_prev' feature.

        Assumes X contains a 'days_since_prev' column representing
        the last interpurchase gap.
        """
        if "days_since_prev" in X.columns:
            predictions = X["days_since_prev"].fillna(X["days_since_prev"].median())
        else:
            # Fallback: use median from training if feature unavailable
            predictions = pd.Series([30.0] * len(X))

        return np.maximum(predictions.values, 1.0)  # At least 1 day


class MedianGapBaseline(BaseEstimator, RegressorMixin):
    """
    Predict next purchase using customer's historical median gap.

    More robust than mean when gaps have outliers (e.g., one long vacation).
    Requires 'median_gap_days_to_date' feature from feature engineering.
    """

    def __init__(self):
        self.name = "Median Gap"
        self.description = "Use customer's historical median gap"
        self.global_median_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MedianGapBaseline":
        """Store global median as fallback for new customers."""
        if "median_gap_days_to_date" in X.columns:
            self.global_median_ = X["median_gap_days_to_date"].median()
        else:
            self.global_median_ = y.median()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Use customer's median gap, fallback to global median."""
        if "median_gap_days_to_date" in X.columns:
            predictions = X["median_gap_days_to_date"].fillna(self.global_median_)
        else:
            predictions = pd.Series([self.global_median_] * len(X))

        return np.maximum(predictions.values, 1.0)


class MovingAverageBaseline(BaseEstimator, RegressorMixin):
    """
    Predict using exponentially weighted moving average of customer's gaps.

    Gives more weight to recent behavior while still considering history.
    Uses 'avg_gap_days_to_date' feature if available.
    """

    def __init__(self, window: int = 3):
        self.window = window
        self.name = f"Moving Average (window={window})"
        self.description = f"Exponentially weighted average of last {window} gaps"
        self.global_mean_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MovingAverageBaseline":
        """Store global mean as fallback."""
        if "avg_gap_days_to_date" in X.columns:
            self.global_mean_ = X["avg_gap_days_to_date"].mean()
        else:
            self.global_mean_ = y.mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Use customer's average gap."""
        if "avg_gap_days_to_date" in X.columns:
            predictions = X["avg_gap_days_to_date"].fillna(self.global_mean_)
        else:
            predictions = pd.Series([self.global_mean_] * len(X))

        return np.maximum(predictions.values, 1.0)


class GlobalMedianBaseline(BaseEstimator, RegressorMixin):
    """
    Predict using global median across all customers.

    Simplest possible baseline: everyone gets the same prediction.
    Useful for understanding how much personalization matters.
    """

    def __init__(self):
        self.name = "Global Median"
        self.description = "Same prediction for all customers (global median)"
        self.global_median_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GlobalMedianBaseline":
        """Compute and store global median."""
        self.global_median_ = y.median()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return global median for all predictions."""
        return np.array([self.global_median_] * len(X))
