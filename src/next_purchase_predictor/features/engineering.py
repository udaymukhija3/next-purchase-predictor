"""Feature engineering for customer transaction data."""

from typing import List, Tuple

import numpy as np
import pandas as pd

from next_purchase_predictor.utils.exceptions import FeatureEngineeringError
from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Engineer features from transaction data for next-purchase prediction.

    This class handles RFM (Recency, Frequency, Monetary) feature engineering
    along with temporal patterns and interpurchase gap statistics.
    """

    def __init__(
        self,
        customer_col: str = "CustomerID",
        date_col: str = "InvoiceDate",
        amount_col: str = "Amount",
    ):
        """
        Initialize the feature engineer.

        Args:
            customer_col: Name of customer ID column
            date_col: Name of transaction date column
            amount_col: Name of transaction amount column
        """
        self.customer_col = customer_col
        self.date_col = date_col
        self.amount_col = amount_col

    def build_training_features(
        self, df: pd.DataFrame, simple: bool = False
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Build training dataset with features and target variable.

        For each transaction except the last per customer, creates features
        available at that point in time to predict days until next purchase.

        Args:
            df: Input dataframe with transactions (already validated and sorted)
            simple: If True, use simple feature set (4 features). If False, use
                   comprehensive feature set (13 features)

        Returns:
            Tuple of (feature matrix X, target y, feature column names)

        Raises:
            FeatureEngineeringError: If feature engineering fails
        """
        try:
            logger.info(
                f"Building {'simple' if simple else 'comprehensive'} training features"
            )

            if simple:
                return self._build_simple_features(df)
            else:
                return self._build_comprehensive_features(df)

        except Exception as e:
            raise FeatureEngineeringError(f"Failed to build training features: {e}") from e

    def _build_simple_features(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Build simple feature set (4 features).

        Features:
            - avg_order_value_so_far: Running average of transaction amounts
            - total_purchases_so_far: Count of orders to date
            - day_of_week: 0-6 (Monday-Sunday)
            - month: 1-12

        Args:
            df: Input dataframe

        Returns:
            Tuple of (X, y, feature_cols)
        """
        work = df.copy()

        # Cumulative features
        work["total_purchases_so_far"] = work.groupby(self.customer_col).cumcount() + 1
        work["cum_amount_sum"] = work.groupby(self.customer_col)[self.amount_col].cumsum()
        work["avg_order_value_so_far"] = (
            work["cum_amount_sum"] / work["total_purchases_so_far"]
        )

        # Temporal features
        work["day_of_week"] = work[self.date_col].dt.dayofweek
        work["month"] = work[self.date_col].dt.month

        # Target: days until next purchase
        next_date = work.groupby(self.customer_col)[self.date_col].shift(-1)
        work["days_until_next"] = (next_date - work[self.date_col]).dt.days

        # Keep only rows where next purchase exists
        train_df = work[work["days_until_next"].notna()].copy()
        train_df["days_until_next"] = train_df["days_until_next"].astype(int)

        feature_cols = [
            "avg_order_value_so_far",
            "total_purchases_so_far",
            "day_of_week",
            "month",
        ]

        X = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y = train_df["days_until_next"]

        logger.info(f"Built simple features: {len(X)} training samples, {len(feature_cols)} features")

        return X, y, feature_cols

    def _build_comprehensive_features(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Build comprehensive feature set (13 features).

        Features include:
            - Temporal: tenure_days, day_of_week, month
            - Frequency: orders_to_date, freq_30d, freq_60d, freq_90d
            - Monetary: total_spent_to_date, avg_amount_to_date, median_amount_to_date
            - Interpurchase gaps: days_since_prev, avg_gap_days_to_date,
              median_gap_days_to_date, std_gap_days_to_date

        Args:
            df: Input dataframe

        Returns:
            Tuple of (X, y, feature_cols)
        """
        work = df.copy()

        # Previous and next transaction dates
        work["prev_txn_date"] = work.groupby(self.customer_col)[self.date_col].shift(1)
        work["next_txn_date"] = work.groupby(self.customer_col)[self.date_col].shift(-1)

        # Days since previous purchase
        work["days_since_prev"] = (work[self.date_col] - work["prev_txn_date"]).dt.days

        # Tenure and order index
        work["customer_first_date"] = work.groupby(self.customer_col)[
            self.date_col
        ].transform("min")
        work["tenure_days"] = (work[self.date_col] - work["customer_first_date"]).dt.days
        work["orders_to_date"] = work.groupby(self.customer_col).cumcount() + 1

        # Temporal features
        work["day_of_week"] = work[self.date_col].dt.dayofweek
        work["month"] = work[self.date_col].dt.month

        # Rolling purchase frequencies (30/60/90 day windows)
        for window_days in [30, 60, 90]:
            work[f"freq_{window_days}d"] = work.groupby(
                self.customer_col, group_keys=False
            ).apply(lambda g: self._rolling_counts(g, window_days))

        # Monetary aggregates
        work["total_spent_to_date"] = work.groupby(self.customer_col)[
            self.amount_col
        ].cumsum()
        work["avg_amount_to_date"] = (
            work.groupby(self.customer_col)[self.amount_col]
            .expanding()
            .mean()
            .reset_index(level=0, drop=True)
        )
        work["median_amount_to_date"] = (
            work.groupby(self.customer_col)[self.amount_col]
            .expanding()
            .median()
            .reset_index(level=0, drop=True)
        )

        # Interpurchase gap statistics
        gap_group = work.groupby(self.customer_col)["days_since_prev"]
        work["avg_gap_days_to_date"] = (
            gap_group.expanding().mean().reset_index(level=0, drop=True)
        )
        work["median_gap_days_to_date"] = (
            gap_group.expanding().median().reset_index(level=0, drop=True)
        )
        work["std_gap_days_to_date"] = (
            gap_group.expanding().std().reset_index(level=0, drop=True)
        )

        # Target: days until next purchase
        work["days_until_next"] = (work["next_txn_date"] - work[self.date_col]).dt.days

        # Keep only rows where next purchase exists
        train_df = work[work["days_until_next"].notna()].copy()
        train_df["days_until_next"] = train_df["days_until_next"].astype(int)

        feature_cols = [
            "days_since_prev",
            "tenure_days",
            "orders_to_date",
            "day_of_week",
            "month",
            "freq_30d",
            "freq_60d",
            "freq_90d",
            "total_spent_to_date",
            "avg_amount_to_date",
            "median_amount_to_date",
            "avg_gap_days_to_date",
            "median_gap_days_to_date",
            "std_gap_days_to_date",
        ]

        # Clean features (replace inf/nan)
        X = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y = train_df["days_until_next"]

        logger.info(
            f"Built comprehensive features: {len(X)} training samples, "
            f"{len(feature_cols)} features"
        )

        return X, y, feature_cols

    def _rolling_counts(self, group: pd.DataFrame, window_days: int) -> pd.Series:
        """
        Compute rolling purchase counts within a time window.

        Args:
            group: Customer transaction group
            window_days: Window size in days

        Returns:
            Series of rolling counts
        """
        dates = group[self.date_col].values
        counts = np.zeros(len(group), dtype=int)
        left = 0

        for right in range(len(group)):
            # Move left pointer while outside window
            while dates[right] - dates[left] > np.timedelta64(window_days, "D"):
                left += 1
            # Count includes current event
            counts[right] = right - left + 1

        return pd.Series(counts, index=group.index)

    def build_prediction_features(self, df: pd.DataFrame, simple: bool = False) -> pd.DataFrame:
        """
        Build features for prediction from latest customer snapshots.

        Takes the most recent transaction per customer and computes features
        at that point in time for prediction.

        Args:
            df: Input dataframe with transactions (validated and sorted)
            simple: If True, use simple feature set. If False, use comprehensive

        Returns:
            Dataframe with features for each customer's latest state

        Raises:
            FeatureEngineeringError: If feature engineering fails
        """
        try:
            logger.info(
                f"Building {'simple' if simple else 'comprehensive'} prediction features"
            )

            if simple:
                return self._build_simple_prediction_features(df)
            else:
                return self._build_comprehensive_prediction_features(df)

        except Exception as e:
            raise FeatureEngineeringError(f"Failed to build prediction features: {e}") from e

    def _build_simple_prediction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build simple features for latest customer snapshots."""
        work = df.copy()

        # Cumulative features
        work["total_purchases_so_far"] = work.groupby(self.customer_col).cumcount() + 1
        work["cum_amount_sum"] = work.groupby(self.customer_col)[self.amount_col].cumsum()
        work["avg_order_value_so_far"] = (
            work["cum_amount_sum"] / work["total_purchases_so_far"]
        )
        work["day_of_week"] = work[self.date_col].dt.dayofweek
        work["month"] = work[self.date_col].dt.month

        # Get latest row per customer
        latest_idx = work.groupby(self.customer_col)[self.date_col].idxmax()
        latest = work.loc[latest_idx].copy()

        feature_cols = [
            "avg_order_value_so_far",
            "total_purchases_so_far",
            "day_of_week",
            "month",
        ]

        latest[feature_cols] = (
            latest[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )

        logger.info(f"Built simple prediction features for {len(latest)} customers")

        return latest

    def _build_comprehensive_prediction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build comprehensive features for latest customer snapshots."""
        work = df.copy()

        # Previous transaction date
        work["prev_txn_date"] = work.groupby(self.customer_col)[self.date_col].shift(1)
        work["days_since_prev"] = (work[self.date_col] - work["prev_txn_date"]).dt.days

        # Tenure and order index
        work["customer_first_date"] = work.groupby(self.customer_col)[
            self.date_col
        ].transform("min")
        work["tenure_days"] = (work[self.date_col] - work["customer_first_date"]).dt.days
        work["orders_to_date"] = work.groupby(self.customer_col).cumcount() + 1

        # Temporal features
        work["day_of_week"] = work[self.date_col].dt.dayofweek
        work["month"] = work[self.date_col].dt.month

        # Rolling frequencies
        for window_days in [30, 60, 90]:
            work[f"freq_{window_days}d"] = work.groupby(
                self.customer_col, group_keys=False
            ).apply(lambda g: self._rolling_counts(g, window_days))

        # Monetary aggregates
        work["total_spent_to_date"] = work.groupby(self.customer_col)[
            self.amount_col
        ].cumsum()
        work["avg_amount_to_date"] = (
            work.groupby(self.customer_col)[self.amount_col]
            .expanding()
            .mean()
            .reset_index(level=0, drop=True)
        )
        work["median_amount_to_date"] = (
            work.groupby(self.customer_col)[self.amount_col]
            .expanding()
            .median()
            .reset_index(level=0, drop=True)
        )

        # Interpurchase gap statistics
        gap_group = work.groupby(self.customer_col)["days_since_prev"]
        work["avg_gap_days_to_date"] = (
            gap_group.expanding().mean().reset_index(level=0, drop=True)
        )
        work["median_gap_days_to_date"] = (
            gap_group.expanding().median().reset_index(level=0, drop=True)
        )
        work["std_gap_days_to_date"] = (
            gap_group.expanding().std().reset_index(level=0, drop=True)
        )

        # Get latest row per customer
        latest_idx = work.groupby(self.customer_col)[self.date_col].idxmax()
        latest = work.loc[latest_idx].copy()

        feature_cols = [
            "days_since_prev",
            "tenure_days",
            "orders_to_date",
            "day_of_week",
            "month",
            "freq_30d",
            "freq_60d",
            "freq_90d",
            "total_spent_to_date",
            "avg_amount_to_date",
            "median_amount_to_date",
            "avg_gap_days_to_date",
            "median_gap_days_to_date",
            "std_gap_days_to_date",
        ]

        latest[feature_cols] = (
            latest[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )

        logger.info(f"Built comprehensive prediction features for {len(latest)} customers")

        return latest
