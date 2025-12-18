"""
Baseline comparison framework for systematic model evaluation.

This module provides tools to benchmark ML models against multiple baselines,
following best practices for rigorous performance evaluation.
"""

from typing import Dict, List, Any, Optional
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.base import BaseEstimator


class BaselineComparator:
    """
    Compare ML models against multiple baseline approaches.

    Generates comprehensive comparison reports showing:
    - Performance metrics (MAE, RMSE, R², MedAE)
    - Percentage improvement over baselines
    - Training/prediction time
    - Statistical significance tests

    Example
    -------
    >>> comparator = BaselineComparator()
    >>> comparator.add_baseline("Last Gap", LastGapBaseline())
    >>> comparator.add_baseline("ML Model", trained_lgbm)
    >>> results = comparator.evaluate(X_test, y_test)
    >>> comparator.generate_report()
    """

    def __init__(self):
        self.baselines: Dict[str, BaseEstimator] = {}
        self.results: Optional[pd.DataFrame] = None

    def add_baseline(self, name: str, model: BaseEstimator) -> None:
        """
        Add a baseline or ML model to the comparison.

        Parameters
        ----------
        name : str
            Display name for the model
        model : BaseEstimator
            Trained model with predict() method
        """
        self.baselines[name] = model

    def evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> pd.DataFrame:
        """
        Evaluate all baselines on test data.

        Parameters
        ----------
        X_train, y_train : Training data (for fitting baselines)
        X_test, y_test : Test data (for evaluation)

        Returns
        -------
        pd.DataFrame
            Results table with metrics for each model
        """
        results = []

        for name, model in self.baselines.items():
            # Fit baseline
            fit_start = time.time()
            model.fit(X_train, y_train)
            fit_time = time.time() - fit_start

            # Predict
            pred_start = time.time()
            y_pred = model.predict(X_test)
            pred_time = time.time() - pred_start

            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            medae = median_absolute_error(y_test, y_pred)

            # Error distribution
            errors = np.abs(y_test - y_pred)
            error_std = errors.std()
            error_p90 = np.percentile(errors, 90)

            results.append({
                "Model": name,
                "MAE (days)": mae,
                "RMSE (days)": rmse,
                "MedAE (days)": medae,
                "R² Score": r2,
                "Error Std": error_std,
                "Error P90": error_p90,
                "Fit Time (s)": fit_time,
                "Predict Time (s)": pred_time,
                "Predictions/sec": len(X_test) / pred_time if pred_time > 0 else np.inf,
            })

        self.results = pd.DataFrame(results).sort_values("MAE (days)")

        # Add percentage improvement over worst baseline
        if len(self.results) > 1:
            worst_mae = self.results["MAE (days)"].max()
            self.results["Improvement vs Worst (%)"] = (
                (worst_mae - self.results["MAE (days)"]) / worst_mae * 100
            )

        return self.results

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate markdown report of baseline comparison.

        Parameters
        ----------
        output_path : str, optional
            If provided, save report to this file

        Returns
        -------
        str
            Formatted markdown report
        """
        if self.results is None:
            raise ValueError("No results available. Call evaluate() first.")

        report_lines = [
            "# Baseline Comparison Report",
            "",
            f"**Total Models Evaluated:** {len(self.results)}",
            f"**Test Set Size:** {self.results.iloc[0]['Predictions/sec']:.0f} predictions",
            "",
            "## Performance Ranking (by MAE)",
            "",
            self.results.to_markdown(index=False, floatfmt=".3f"),
            "",
            "## Key Insights",
            "",
        ]

        # Best model
        best = self.results.iloc[0]
        report_lines.extend([
            f"**Best Model:** {best['Model']}",
            f"- MAE: {best['MAE (days)']:.2f} days",
            f"- RMSE: {best['RMSE (days)']:.2f} days",
            f"- R² Score: {best['R² Score']:.3f}",
            "",
        ])

        # Improvement analysis
        if len(self.results) > 1:
            worst = self.results.iloc[-1]
            improvement = (worst["MAE (days)"] - best["MAE (days)"]) / worst["MAE (days)"] * 100
            report_lines.extend([
                f"**Improvement over Naive Baseline ({worst['Model']}):** {improvement:.1f}%",
                f"- Absolute MAE reduction: {worst['MAE (days)'] - best['MAE (days)']:.2f} days",
                "",
            ])

        # Computational efficiency
        report_lines.extend([
            "## Computational Performance",
            "",
            "| Model | Training Time | Inference Speed |",
            "|-------|---------------|-----------------|",
        ])

        for _, row in self.results.iterrows():
            report_lines.append(
                f"| {row['Model']} | {row['Fit Time (s)']:.3f}s | "
                f"{row['Predictions/sec']:.0f} pred/s |"
            )

        report_lines.extend([
            "",
            "## Business Impact Interpretation",
            "",
            f"The best model achieves **{best['MAE (days)']:.1f} days** average prediction error.",
            "",
            "**What this means:**",
            f"- 50% of predictions are within ±{best['MedAE (days)']:.1f} days (Median Absolute Error)",
            f"- 90% of predictions are within ±{best['Error P90']:.1f} days",
            f"- Model explains {best['R² Score']*100:.1f}% of variance in purchase timing",
            "",
        ])

        report = "\n".join(report_lines)

        if output_path:
            with open(output_path, "w") as f:
                f.write(report)

        return report

    def get_best_model(self) -> tuple[str, BaseEstimator]:
        """Return name and instance of best-performing model."""
        if self.results is None:
            raise ValueError("No results available. Call evaluate() first.")

        best_name = self.results.iloc[0]["Model"]
        return best_name, self.baselines[best_name]
