"""Tests for feature engineering."""

import pandas as pd
import pytest

from next_purchase_predictor.features.engineering import FeatureEngineer


def test_feature_engineer_init():
    """Test FeatureEngineer initialization."""
    engineer = FeatureEngineer()
    assert engineer.customer_col == "CustomerID"
    assert engineer.date_col == "InvoiceDate"
    assert engineer.amount_col == "Amount"


def test_build_simple_features(sample_transactions: pd.DataFrame):
    """Test simple feature engineering."""
    engineer = FeatureEngineer()
    X, y, feature_names = engineer.build_training_features(
        sample_transactions, simple=True
    )

    assert len(X) > 0
    assert len(y) == len(X)
    assert len(feature_names) == 4
    assert "avg_order_value_so_far" in feature_names
    assert "total_purchases_so_far" in feature_names
    assert "day_of_week" in feature_names
    assert "month" in feature_names


def test_build_comprehensive_features(sample_transactions: pd.DataFrame):
    """Test comprehensive feature engineering."""
    engineer = FeatureEngineer()
    X, y, feature_names = engineer.build_training_features(
        sample_transactions, simple=False
    )

    assert len(X) > 0
    assert len(y) == len(X)
    assert len(feature_names) > 4  # More than simple features
    assert "freq_30d" in feature_names
    assert "avg_gap_days_to_date" in feature_names


def test_build_prediction_features(sample_transactions: pd.DataFrame):
    """Test prediction feature engineering."""
    engineer = FeatureEngineer()
    latest = engineer.build_prediction_features(sample_transactions, simple=True)

    assert len(latest) == sample_transactions["CustomerID"].nunique()
    assert "avg_order_value_so_far" in latest.columns
