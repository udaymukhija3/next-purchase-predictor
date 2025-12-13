"""
Business metrics and ROI calculation for customer value optimization.

This module translates ML predictions into business impact metrics that
executives and stakeholders can understand and act upon.
"""

from .metrics import BusinessMetricsCalculator, CampaignROI, SegmentAnalysis
from .impact_simulator import InterventionSimulator

__all__ = [
    "BusinessMetricsCalculator",
    "CampaignROI",
    "SegmentAnalysis",
    "InterventionSimulator",
]
