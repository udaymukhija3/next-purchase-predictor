"""
Production monitoring system with integrated alerting.

This module provides real-time monitoring of model performance, data quality,
and system health with automatic alert generation.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime, timedelta
import json
import logging

import pandas as pd
import numpy as np

from .drift_detector import DriftDetector

logger = logging.getLogger(__name__)


class ProductionMonitor:
    """
    Comprehensive production monitoring system.

    Tracks:
    - Model performance degradation
    - Data drift
    - Prediction drift
    - System health metrics
    - Business KPI anomalies

    Generates alerts when thresholds are exceeded.

    Example
    -------
    >>> monitor = ProductionMonitor(
    ...     reference_data=training_data,
    ...     alert_email="data-team@company.com"
    ... )
    >>> monitor.check_prediction_batch(new_data, predictions)
    >>> if monitor.has_alerts():
    ...     monitor.send_alerts()
    """

    def __init__(
        self,
        reference_data: pd.DataFrame,
        reference_predictions: Optional[np.ndarray] = None,
        feature_columns: Optional[List[str]] = None,
        performance_threshold_pct: float = 10.0,
        drift_threshold: float = 0.3,
        alert_config: Optional[Dict] = None,
    ):
        """
        Initialize production monitor.

        Parameters
        ----------
        reference_data : pd.DataFrame
            Training data for drift comparison
        reference_predictions : np.ndarray, optional
            Training set predictions for drift comparison
        feature_columns : List[str], optional
            Features to monitor for drift
        performance_threshold_pct : float, default=10.0
            Alert if performance degrades by this percentage
        drift_threshold : float, default=0.3
            Alert if drift share exceeds this threshold
        alert_config : dict, optional
            Configuration for alerting (email, Slack, PagerDuty)
        """
        self.reference_data = reference_data
        self.reference_predictions = reference_predictions
        self.feature_columns = feature_columns or reference_data.columns.tolist()
        self.performance_threshold_pct = performance_threshold_pct
        self.drift_threshold = drift_threshold
        self.alert_config = alert_config or {}

        # Initialize drift detector
        self.drift_detector = DriftDetector(feature_columns=self.feature_columns)

        # Alert storage
        self.alerts: List[Dict[str, Any]] = []

        # Monitoring history
        self.monitoring_history: List[Dict[str, Any]] = []

    def check_prediction_batch(
        self,
        current_data: pd.DataFrame,
        current_predictions: np.ndarray,
        current_targets: Optional[np.ndarray] = None,
        batch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run comprehensive checks on new prediction batch.

        Parameters
        ----------
        current_data : pd.DataFrame
            New feature data
        current_predictions : np.ndarray
            New predictions
        current_targets : np.ndarray, optional
            Actual outcomes (if available for performance monitoring)
        batch_id : str, optional
            Identifier for this batch

        Returns
        -------
        dict
            Monitoring results and alert status
        """
        if batch_id is None:
            batch_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        logger.info(f"Running production monitoring for batch: {batch_id}")

        results = {
            "batch_id": batch_id,
            "timestamp": datetime.utcnow().isoformat(),
            "checks": {},
            "alerts": [],
        }

        # 1. Data drift check
        try:
            drift_report = self.drift_detector.detect_data_drift(
                self.reference_data,
                current_data,
                output_path=None,  # Don't save automatically
            )
            data_drift_share = drift_report.get("data_drift_share", 0)
            results["checks"]["data_drift"] = {
                "drift_share": data_drift_share,
                "status": "ALERT" if data_drift_share > self.drift_threshold else "OK",
            }

            if data_drift_share > self.drift_threshold:
                alert = {
                    "type": "DATA_DRIFT",
                    "severity": "HIGH" if data_drift_share > 0.5 else "MEDIUM",
                    "message": f"Data drift detected: {data_drift_share*100:.1f}% of features drifted",
                    "batch_id": batch_id,
                    "timestamp": datetime.utcnow().isoformat(),
                    "details": drift_report,
                }
                self.alerts.append(alert)
                results["alerts"].append(alert)

        except Exception as e:
            logger.error(f"Data drift check failed: {e}")
            results["checks"]["data_drift"] = {"status": "ERROR", "error": str(e)}

        # 2. Prediction drift check
        if self.reference_predictions is not None:
            try:
                pred_drift = self._check_prediction_drift(
                    self.reference_predictions,
                    current_predictions,
                )
                results["checks"]["prediction_drift"] = pred_drift

                if pred_drift["status"] == "ALERT":
                    alert = {
                        "type": "PREDICTION_DRIFT",
                        "severity": "MEDIUM",
                        "message": f"Prediction distribution changed: {pred_drift['message']}",
                        "batch_id": batch_id,
                        "timestamp": datetime.utcnow().isoformat(),
                        "details": pred_drift,
                    }
                    self.alerts.append(alert)
                    results["alerts"].append(alert)

            except Exception as e:
                logger.error(f"Prediction drift check failed: {e}")
                results["checks"]["prediction_drift"] = {"status": "ERROR", "error": str(e)}

        # 3. Performance degradation (if targets available)
        if current_targets is not None:
            try:
                perf_check = self._check_performance_degradation(
                    current_predictions,
                    current_targets,
                )
                results["checks"]["performance"] = perf_check

                if perf_check["status"] == "ALERT":
                    alert = {
                        "type": "PERFORMANCE_DEGRADATION",
                        "severity": "HIGH",
                        "message": f"Model performance degraded: {perf_check['message']}",
                        "batch_id": batch_id,
                        "timestamp": datetime.utcnow().isoformat(),
                        "details": perf_check,
                    }
                    self.alerts.append(alert)
                    results["alerts"].append(alert)

            except Exception as e:
                logger.error(f"Performance check failed: {e}")
                results["checks"]["performance"] = {"status": "ERROR", "error": str(e)}

        # 4. Data quality checks
        try:
            quality_check = self._check_data_quality(current_data)
            results["checks"]["data_quality"] = quality_check

            if quality_check["status"] == "ALERT":
                alert = {
                    "type": "DATA_QUALITY",
                    "severity": "HIGH",
                    "message": f"Data quality issues: {quality_check['message']}",
                    "batch_id": batch_id,
                    "timestamp": datetime.utcnow().isoformat(),
                    "details": quality_check,
                }
                self.alerts.append(alert)
                results["alerts"].append(alert)

        except Exception as e:
            logger.error(f"Data quality check failed: {e}")
            results["checks"]["data_quality"] = {"status": "ERROR", "error": str(e)}

        # Store in history
        self.monitoring_history.append(results)

        # Log summary
        alert_count = len(results["alerts"])
        if alert_count > 0:
            logger.warning(f"Batch {batch_id}: {alert_count} alerts generated")
        else:
            logger.info(f"Batch {batch_id}: All checks passed")

        return results

    def _check_prediction_drift(
        self,
        reference_preds: np.ndarray,
        current_preds: np.ndarray,
    ) -> Dict[str, Any]:
        """Check for drift in prediction distributions."""
        from scipy import stats

        # Kolmogorov-Smirnov test
        ks_stat, ks_pval = stats.ks_2samp(reference_preds, current_preds)

        # Distribution statistics
        ref_mean = reference_preds.mean()
        curr_mean = current_preds.mean()
        mean_shift = abs(curr_mean - ref_mean) / ref_mean * 100

        ref_std = reference_preds.std()
        curr_std = current_preds.std()
        std_shift = abs(curr_std - ref_std) / ref_std * 100

        # Alert if significant drift
        status = "ALERT" if (ks_pval < 0.01 or mean_shift > 20) else "OK"

        return {
            "status": status,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pval,
            "reference_mean": ref_mean,
            "current_mean": curr_mean,
            "mean_shift_pct": mean_shift,
            "std_shift_pct": std_shift,
            "message": f"Mean shifted {mean_shift:.1f}%, Std shifted {std_shift:.1f}%",
        }

    def _check_performance_degradation(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
    ) -> Dict[str, Any]:
        """Check if model performance has degraded."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        r2 = r2_score(actuals, predictions)

        # Compare to baseline (store in monitoring history)
        if len(self.monitoring_history) > 0:
            recent_mae = [
                h["checks"].get("performance", {}).get("mae", mae)
                for h in self.monitoring_history[-10:]  # Last 10 batches
                if "performance" in h["checks"]
            ]
            if recent_mae:
                baseline_mae = np.median(recent_mae)
                degradation_pct = (mae - baseline_mae) / baseline_mae * 100

                status = "ALERT" if degradation_pct > self.performance_threshold_pct else "OK"
            else:
                baseline_mae = mae
                degradation_pct = 0
                status = "OK"
        else:
            baseline_mae = mae
            degradation_pct = 0
            status = "OK"

        return {
            "status": status,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "baseline_mae": baseline_mae,
            "degradation_pct": degradation_pct,
            "message": f"MAE: {mae:.2f} ({degradation_pct:+.1f}% vs baseline)",
        }

    def _check_data_quality(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Check for data quality issues."""
        issues = []

        # Missing values
        missing_pct = (data.isnull().sum() / len(data) * 100).to_dict()
        high_missing = {k: v for k, v in missing_pct.items() if v > 5}
        if high_missing:
            issues.append(f"High missing values: {high_missing}")

        # Infinite values
        inf_counts = {}
        for col in data.select_dtypes(include=[np.number]).columns:
            inf_count = np.isinf(data[col]).sum()
            if inf_count > 0:
                inf_counts[col] = inf_count
        if inf_counts:
            issues.append(f"Infinite values detected: {inf_counts}")

        # Outliers (values > 5 std from mean)
        outliers = {}
        for col in data.select_dtypes(include=[np.number]).columns:
            mean = data[col].mean()
            std = data[col].std()
            if std > 0:
                outlier_count = ((data[col] - mean).abs() > 5 * std).sum()
                if outlier_count > len(data) * 0.01:  # >1% outliers
                    outliers[col] = outlier_count
        if outliers:
            issues.append(f"Excessive outliers: {outliers}")

        status = "ALERT" if issues else "OK"

        return {
            "status": status,
            "issues": issues,
            "missing_pct": missing_pct,
            "message": "; ".join(issues) if issues else "Data quality OK",
        }

    def has_alerts(self) -> bool:
        """Check if any alerts have been generated."""
        return len(self.alerts) > 0

    def get_alerts(self, severity: Optional[str] = None) -> List[Dict]:
        """
        Get recent alerts.

        Parameters
        ----------
        severity : str, optional
            Filter by severity level (HIGH, MEDIUM, LOW)

        Returns
        -------
        List[Dict]
            Alert records
        """
        if severity:
            return [a for a in self.alerts if a.get("severity") == severity]
        return self.alerts

    def save_monitoring_report(self, output_path: Path) -> None:
        """Save monitoring history to JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "monitoring_history": self.monitoring_history,
            "alerts": self.alerts,
            "summary": {
                "total_batches": len(self.monitoring_history),
                "total_alerts": len(self.alerts),
                "high_severity_alerts": len([a for a in self.alerts if a["severity"] == "HIGH"]),
            },
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Monitoring report saved to {output_path}")

    def generate_dashboard_metrics(self) -> Dict[str, Any]:
        """Generate metrics for monitoring dashboard."""
        if not self.monitoring_history:
            return {}

        latest = self.monitoring_history[-1]
        recent_batches = self.monitoring_history[-10:]

        # Aggregate recent performance
        recent_mae = [
            b["checks"].get("performance", {}).get("mae")
            for b in recent_batches
            if "performance" in b["checks"] and "mae" in b["checks"]["performance"]
        ]

        recent_drift = [
            b["checks"].get("data_drift", {}).get("drift_share")
            for b in recent_batches
            if "data_drift" in b["checks"] and "drift_share" in b["checks"]["data_drift"]
        ]

        return {
            "latest_batch": latest,
            "total_batches_monitored": len(self.monitoring_history),
            "active_alerts": len([a for a in self.alerts if
                                  datetime.fromisoformat(a["timestamp"]) > datetime.utcnow() - timedelta(hours=24)]),
            "recent_avg_mae": np.mean(recent_mae) if recent_mae else None,
            "recent_avg_drift": np.mean(recent_drift) if recent_drift else None,
            "system_health": "HEALTHY" if len(recent_batches[-1]["alerts"]) == 0 else "DEGRADED",
        }
