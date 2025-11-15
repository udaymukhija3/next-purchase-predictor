"""
Data and model drift detection using Evidently.

This module provides tools to detect:
- Data drift (changes in feature distributions)
- Prediction drift (changes in model outputs)
- Target drift (changes in target distribution)
- Model performance degradation
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import (
    DataDriftPreset,
    DataQualityPreset,
    RegressionPreset,
    TargetDriftPreset,
)
from evidently.report import Report
from evidently.test_preset import DataDriftTestPreset, NoTargetPerformanceTestPreset
from evidently.test_suite import TestSuite

from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)


class DriftDetector:
    """
    Detect data and model drift using Evidently.

    Monitors changes in data distributions, predictions, and model performance.
    """

    def __init__(
        self,
        feature_columns: List[str],
        target_column: str = "target",
        prediction_column: str = "prediction",
    ):
        """
        Initialize drift detector.

        Args:
            feature_columns: List of feature column names
            target_column: Name of target column
            prediction_column: Name of prediction column
        """
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.prediction_column = prediction_column

        # Column mapping for Evidently
        self.column_mapping = ColumnMapping(
            target=target_column,
            prediction=prediction_column,
            numerical_features=feature_columns,
        )

        logger.info(f"DriftDetector initialized with {len(feature_columns)} features")

    def detect_data_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        save_path: Optional[Path] = None,
    ) -> Tuple[Report, Dict]:
        """
        Detect data drift between reference and current datasets.

        Args:
            reference_data: Reference (training) dataset
            current_data: Current (production) dataset
            save_path: Optional path to save HTML report

        Returns:
            Tuple of (Report object, drift summary dict)
        """
        logger.info("Detecting data drift...")

        # Create report
        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])

        report.run(
            reference_data=reference_data[self.feature_columns],
            current_data=current_data[self.feature_columns],
            column_mapping=self.column_mapping,
        )

        # Extract drift summary
        drift_results = report.as_dict()
        metrics = drift_results.get("metrics", [])

        # Find data drift metric
        drift_summary = {"drift_detected": False, "drift_share": 0.0, "drifted_features": []}

        for metric in metrics:
            if metric.get("metric") == "DatasetDriftMetric":
                result = metric.get("result", {})
                drift_summary["drift_detected"] = result.get("dataset_drift", False)
                drift_summary["drift_share"] = result.get("drift_share", 0.0)
                drift_summary["number_of_drifted_columns"] = result.get(
                    "number_of_drifted_columns", 0
                )

                # Get drifted features
                drift_by_columns = result.get("drift_by_columns", {})
                drift_summary["drifted_features"] = [
                    col
                    for col, info in drift_by_columns.items()
                    if info.get("drift_detected", False)
                ]
                break

        # Save report
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(save_path))
            logger.info(f"Data drift report saved to {save_path}")

        # Log summary
        if drift_summary["drift_detected"]:
            logger.warning(
                f"⚠️ Data drift detected! {drift_summary['drift_share']*100:.1f}% of features drifted"
            )
            logger.warning(f"Drifted features: {drift_summary['drifted_features']}")
        else:
            logger.info("✓ No significant data drift detected")

        return report, drift_summary

    def detect_target_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        save_path: Optional[Path] = None,
    ) -> Tuple[Report, Dict]:
        """
        Detect target drift.

        Args:
            reference_data: Reference dataset with target
            current_data: Current dataset with target
            save_path: Optional path to save HTML report

        Returns:
            Tuple of (Report object, drift summary dict)
        """
        logger.info("Detecting target drift...")

        # Create report
        report = Report(metrics=[TargetDriftPreset()])

        report.run(
            reference_data=reference_data[[self.target_column]],
            current_data=current_data[[self.target_column]],
            column_mapping=self.column_mapping,
        )

        # Extract drift summary
        drift_results = report.as_dict()
        metrics = drift_results.get("metrics", [])

        drift_summary = {"drift_detected": False, "drift_score": None}

        for metric in metrics:
            if metric.get("metric") == "ColumnDriftMetric":
                result = metric.get("result", {})
                drift_summary["drift_detected"] = result.get("drift_detected", False)
                drift_summary["drift_score"] = result.get("drift_score", None)
                break

        # Save report
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(save_path))
            logger.info(f"Target drift report saved to {save_path}")

        # Log summary
        if drift_summary["drift_detected"]:
            logger.warning(f"⚠️ Target drift detected! Score: {drift_summary['drift_score']}")
        else:
            logger.info("✓ No significant target drift detected")

        return report, drift_summary

    def detect_prediction_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        save_path: Optional[Path] = None,
    ) -> Tuple[Report, Dict]:
        """
        Detect prediction drift (changes in model outputs).

        Args:
            reference_data: Reference dataset with predictions
            current_data: Current dataset with predictions
            save_path: Optional path to save HTML report

        Returns:
            Tuple of (Report object, drift summary dict)
        """
        logger.info("Detecting prediction drift...")

        # Create custom column mapping for predictions
        prediction_mapping = ColumnMapping(prediction=self.prediction_column)

        # Create report
        report = Report(metrics=[TargetDriftPreset(columns=[self.prediction_column])])

        report.run(
            reference_data=reference_data[[self.prediction_column]],
            current_data=current_data[[self.prediction_column]],
            column_mapping=prediction_mapping,
        )

        # Extract drift summary
        drift_results = report.as_dict()
        metrics = drift_results.get("metrics", [])

        drift_summary = {"drift_detected": False, "drift_score": None}

        for metric in metrics:
            if metric.get("metric") == "ColumnDriftMetric":
                result = metric.get("result", {})
                drift_summary["drift_detected"] = result.get("drift_detected", False)
                drift_summary["drift_score"] = result.get("drift_score", None)
                break

        # Save report
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(save_path))
            logger.info(f"Prediction drift report saved to {save_path}")

        # Log summary
        if drift_summary["drift_detected"]:
            logger.warning(
                f"⚠️ Prediction drift detected! Score: {drift_summary['drift_score']}"
            )
        else:
            logger.info("✓ No significant prediction drift detected")

        return report, drift_summary

    def detect_model_performance_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        save_path: Optional[Path] = None,
    ) -> Tuple[Report, Dict]:
        """
        Detect model performance degradation.

        Args:
            reference_data: Reference dataset with target and predictions
            current_data: Current dataset with target and predictions
            save_path: Optional path to save HTML report

        Returns:
            Tuple of (Report object, performance summary dict)
        """
        logger.info("Detecting model performance drift...")

        # Create report
        report = Report(metrics=[RegressionPreset()])

        # Prepare data with both target and prediction
        ref_cols = [self.target_column, self.prediction_column] + self.feature_columns
        cur_cols = [self.target_column, self.prediction_column] + self.feature_columns

        report.run(
            reference_data=reference_data[ref_cols],
            current_data=current_data[cur_cols],
            column_mapping=self.column_mapping,
        )

        # Extract performance summary
        perf_results = report.as_dict()
        metrics = perf_results.get("metrics", [])

        perf_summary = {
            "current_mae": None,
            "current_rmse": None,
            "current_r2": None,
            "reference_mae": None,
            "reference_rmse": None,
            "reference_r2": None,
        }

        for metric in metrics:
            metric_name = metric.get("metric")
            result = metric.get("result", {})

            if metric_name == "RegressionQualityMetric":
                current = result.get("current", {})
                reference = result.get("reference", {})

                perf_summary["current_mae"] = current.get("mean_abs_error")
                perf_summary["current_rmse"] = current.get("rmse")
                perf_summary["current_r2"] = current.get("r2_score")

                perf_summary["reference_mae"] = reference.get("mean_abs_error")
                perf_summary["reference_rmse"] = reference.get("rmse")
                perf_summary["reference_r2"] = reference.get("r2_score")
                break

        # Save report
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(save_path))
            logger.info(f"Model performance report saved to {save_path}")

        # Log summary
        if perf_summary["current_mae"] and perf_summary["reference_mae"]:
            mae_change = (
                (perf_summary["current_mae"] - perf_summary["reference_mae"])
                / perf_summary["reference_mae"]
                * 100
            )

            if mae_change > 10:
                logger.warning(f"⚠️ Model performance degraded! MAE increased by {mae_change:.1f}%")
            else:
                logger.info(f"✓ Model performance stable (MAE change: {mae_change:.1f}%)")

        return report, perf_summary

    def run_comprehensive_monitoring(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        output_dir: Path,
    ) -> Dict:
        """
        Run comprehensive drift and performance monitoring.

        Args:
            reference_data: Reference dataset
            current_data: Current dataset
            output_dir: Directory to save reports

        Returns:
            Dictionary with all monitoring results
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Running comprehensive drift monitoring...")

        results = {}

        # Data drift
        _, data_drift = self.detect_data_drift(
            reference_data, current_data, save_path=output_dir / "data_drift.html"
        )
        results["data_drift"] = data_drift

        # Target drift (if available)
        if self.target_column in current_data.columns:
            _, target_drift = self.detect_target_drift(
                reference_data, current_data, save_path=output_dir / "target_drift.html"
            )
            results["target_drift"] = target_drift

        # Prediction drift (if available)
        if self.prediction_column in current_data.columns:
            _, pred_drift = self.detect_prediction_drift(
                reference_data, current_data, save_path=output_dir / "prediction_drift.html"
            )
            results["prediction_drift"] = pred_drift

        # Performance drift (if both target and predictions available)
        if (
            self.target_column in current_data.columns
            and self.prediction_column in current_data.columns
        ):
            _, perf_drift = self.detect_model_performance_drift(
                reference_data, current_data, save_path=output_dir / "performance_drift.html"
            )
            results["performance"] = perf_drift

        logger.info(f"Comprehensive monitoring complete. Reports saved to {output_dir}")

        return results

    def run_test_suite(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        save_path: Optional[Path] = None,
    ) -> Tuple[TestSuite, bool]:
        """
        Run automated test suite for drift detection.

        Args:
            reference_data: Reference dataset
            current_data: Current dataset
            save_path: Optional path to save HTML report

        Returns:
            Tuple of (TestSuite object, tests_passed boolean)
        """
        logger.info("Running drift detection test suite...")

        # Create test suite
        tests = TestSuite(tests=[DataDriftTestPreset(), NoTargetPerformanceTestPreset()])

        tests.run(
            reference_data=reference_data[self.feature_columns],
            current_data=current_data[self.feature_columns],
            column_mapping=self.column_mapping,
        )

        # Check if tests passed
        test_results = tests.as_dict()
        tests_passed = test_results.get("summary", {}).get("all_passed", False)

        # Save report
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            tests.save_html(str(save_path))
            logger.info(f"Test suite report saved to {save_path}")

        # Log results
        if tests_passed:
            logger.info("✓ All drift detection tests passed")
        else:
            logger.warning("⚠️ Some drift detection tests failed")

        return tests, tests_passed
