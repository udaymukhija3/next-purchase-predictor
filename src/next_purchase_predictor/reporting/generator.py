"""Generate at-risk customer reports with risk scoring."""

from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from next_purchase_predictor.utils.exceptions import ReportGenerationError
from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """Generate at-risk customer reports from predictions."""

    def __init__(
        self,
        lapse_threshold_days: int = 60,
        risk_ratio_threshold: float = 1.0,
        customer_col: str = "CustomerID",
        date_col: str = "InvoiceDate",
    ):
        """
        Initialize report generator.

        Args:
            lapse_threshold_days: Absolute days threshold for at-risk flagging
            risk_ratio_threshold: Risk score threshold (days_since / predicted_days)
            customer_col: Customer ID column name
            date_col: Transaction date column name
        """
        self.lapse_threshold_days = lapse_threshold_days
        self.risk_ratio_threshold = risk_ratio_threshold
        self.customer_col = customer_col
        self.date_col = date_col

    def generate(
        self,
        customer_features: pd.DataFrame,
        predictions: np.ndarray,
        output_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        """
        Generate at-risk customer report.

        Args:
            customer_features: DataFrame with latest customer features including date
            predictions: Predicted days until next purchase (aligned with customer_features)
            output_path: Optional path to save CSV report

        Returns:
            DataFrame with at-risk customer report

        Raises:
            ReportGenerationError: If report generation fails
        """
        try:
            logger.info(f"Generating report for {len(customer_features)} customers")

            if len(customer_features) != len(predictions):
                raise ValueError(
                    f"Dimension mismatch: {len(customer_features)} customers "
                    f"but {len(predictions)} predictions"
                )

            # Prepare report dataframe
            report = customer_features.copy()
            report["predicted_days_until_next"] = predictions

            # Calculate days since last purchase
            today = pd.Timestamp(datetime.utcnow().date())
            report["last_purchase_date"] = report[self.date_col]
            report["days_since_last_purchase"] = (
                today - report["last_purchase_date"]
            ).dt.days

            # Calculate predicted next purchase date
            report["predicted_next_purchase_date"] = report["last_purchase_date"] + pd.to_timedelta(
                report["predicted_days_until_next"].round().astype(int), unit="D"
            )

            # Calculate days overdue
            report["days_overdue_vs_pred"] = (
                report["days_since_last_purchase"] - report["predicted_days_until_next"]
            )

            # Calculate risk score (avoid division by zero)
            report["risk_score"] = report["days_since_last_purchase"] / report[
                "predicted_days_until_next"
            ].replace(0, np.nan)
            report["risk_score"] = report["risk_score"].fillna(np.inf)

            # Flag at-risk customers using multiple criteria
            at_risk_absolute = report["days_since_last_purchase"] >= self.lapse_threshold_days
            at_risk_ratio = report["risk_score"] >= self.risk_ratio_threshold
            report["at_risk"] = at_risk_absolute | at_risk_ratio

            # Add risk category
            report["risk_category"] = pd.cut(
                report["risk_score"],
                bins=[0, 0.5, 1.0, 1.5, np.inf],
                labels=["Low", "Medium", "High", "Critical"],
            )

            # Select and order output columns
            output_cols = [
                self.customer_col,
                "last_purchase_date",
                "days_since_last_purchase",
                "predicted_days_until_next",
                "predicted_next_purchase_date",
                "risk_score",
                "risk_category",
                "days_overdue_vs_pred",
                "at_risk",
            ]

            # Add available feature columns
            feature_cols = [
                "orders_to_date",
                "total_spent_to_date",
                "avg_amount_to_date",
                "avg_gap_days_to_date",
                "freq_90d",
                "tenure_days",
            ]
            for col in feature_cols:
                if col in report.columns:
                    output_cols.append(col)

            # Filter to available columns
            available_cols = [col for col in output_cols if col in report.columns]
            report_final = report[available_cols].copy()

            # Sort by risk level and score
            report_final = report_final.sort_values(
                ["at_risk", "risk_score", "days_overdue_vs_pred"],
                ascending=[False, False, False],
            )

            # Log statistics
            at_risk_count = report_final["at_risk"].sum()
            at_risk_pct = (at_risk_count / len(report_final) * 100) if len(report_final) > 0 else 0

            logger.info(
                f"Report generated: {at_risk_count} at-risk customers "
                f"({at_risk_pct:.1f}% of total)"
            )

            # Log risk category breakdown
            if "risk_category" in report_final.columns:
                category_counts = report_final["risk_category"].value_counts()
                logger.info(f"Risk breakdown: {category_counts.to_dict()}")

            # Save to CSV if path provided
            if output_path:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                report_final.to_csv(output_path, index=False)
                logger.info(f"Report saved to: {output_path}")

            return report_final

        except Exception as e:
            raise ReportGenerationError(f"Report generation failed: {e}") from e

    def generate_summary_stats(self, report: pd.DataFrame) -> dict:
        """
        Generate summary statistics from a report.

        Args:
            report: At-risk customer report DataFrame

        Returns:
            Dictionary with summary statistics
        """
        total_customers = len(report)
        at_risk_customers = report["at_risk"].sum() if "at_risk" in report.columns else 0
        at_risk_pct = (at_risk_customers / total_customers * 100) if total_customers > 0 else 0

        stats = {
            "total_customers": int(total_customers),
            "at_risk_customers": int(at_risk_customers),
            "at_risk_percentage": float(at_risk_pct),
            "avg_days_since_last_purchase": float(
                report["days_since_last_purchase"].mean()
                if "days_since_last_purchase" in report.columns
                else 0
            ),
            "avg_predicted_days": float(
                report["predicted_days_until_next"].mean()
                if "predicted_days_until_next" in report.columns
                else 0
            ),
        }

        if "risk_category" in report.columns:
            stats["risk_category_breakdown"] = report["risk_category"].value_counts().to_dict()

        return stats

    def generate_dataframe(
        self, customer_features: pd.DataFrame, predictions: np.ndarray
    ) -> pd.DataFrame:
        """
        Generate at-risk customer report as DataFrame without saving.

        Convenience method for in-memory report generation.

        Args:
            customer_features: DataFrame with latest customer features
            predictions: Predicted days until next purchase

        Returns:
            DataFrame with at-risk customer report
        """
        return self.generate(customer_features, predictions, output_path=None)
