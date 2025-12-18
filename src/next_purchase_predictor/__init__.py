"""
Customer Lifetime Value Optimization System

Enterprise ML system for customer retention optimization through
multi-objective predictive analytics.
"""

__version__ = "2.0.0"
__author__ = "Uday Mukhija"
__email__ = "udaymukhija3@gmail.com"

# Core modules
from next_purchase_predictor.features.engineering import FeatureEngineer

# Multi-objective prediction
from next_purchase_predictor.models.multi_objective import (
    MultiObjectivePredictor,
    PredictionOutput,
)

# Baseline comparison
from next_purchase_predictor.baselines.benchmark import BaselineComparator
from next_purchase_predictor.baselines.naive_baselines import (
    LastGapBaseline,
    MedianGapBaseline,
    GlobalMedianBaseline,
)

# Business metrics
from next_purchase_predictor.business.metrics import BusinessMetricsCalculator
from next_purchase_predictor.business.impact_simulator import InterventionSimulator

# Production monitoring
from next_purchase_predictor.monitoring.production_monitor import ProductionMonitor
from next_purchase_predictor.monitoring.drift_detector import DriftDetector

__all__ = [
    # Feature engineering
    "FeatureEngineer",
    # Multi-objective models
    "MultiObjectivePredictor",
    "PredictionOutput",
    # Baselines
    "BaselineComparator",
    "LastGapBaseline",
    "MedianGapBaseline",
    "GlobalMedianBaseline",
    # Business metrics
    "BusinessMetricsCalculator",
    "InterventionSimulator",
    # Monitoring
    "ProductionMonitor",
    "DriftDetector",
]
