"""
Statistical baseline models using time series methods.

These models apply classical statistical approaches (exponential smoothing)
to the purchase prediction problem without machine learning.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class ExponentialSmoothingBaseline(BaseEstimator, RegressorMixin):
    """
    Exponential smoothing forecast for next purchase timing.

    Applies simple exponential smoothing with configurable alpha parameter.
    More recent gaps get higher weight in the prediction.

    Formula: prediction = alpha * last_gap + (1-alpha) * historical_avg

    Parameters
    ----------
    alpha : float, default=0.3
        Smoothing parameter (0 to 1). Higher values give more weight to recent data.
    """

    def __init__(self, alpha: float = 0.3):
        if not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

        self.alpha = alpha
        self.name = f"Exponential Smoothing (α={alpha})"
        self.description = f"Weighted average with alpha={alpha}"
        self.global_mean_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ExponentialSmoothingBaseline":
        """Store global mean for fallback."""
        self.global_mean_ = y.mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Apply exponential smoothing to customer gap statistics.

        Uses both 'days_since_prev' (most recent) and 'avg_gap_days_to_date' (history).
        """
        if "days_since_prev" in X.columns and "avg_gap_days_to_date" in X.columns:
            recent = X["days_since_prev"].fillna(self.global_mean_)
            historical = X["avg_gap_days_to_date"].fillna(self.global_mean_)
            predictions = self.alpha * recent + (1 - self.alpha) * historical
        elif "avg_gap_days_to_date" in X.columns:
            predictions = X["avg_gap_days_to_date"].fillna(self.global_mean_)
        else:
            predictions = pd.Series([self.global_mean_] * len(X))

        return np.maximum(predictions.values, 1.0)
