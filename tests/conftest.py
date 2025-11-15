"""Pytest configuration and shared fixtures."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_transactions() -> pd.DataFrame:
    """Generate sample transaction data for testing."""
    np.random.seed(42)

    data = []
    customers = ["CUST001", "CUST002", "CUST003"]
    start_date = datetime(2023, 1, 1)

    for customer_id in customers:
        n_purchases = np.random.randint(5, 15)
        current_date = start_date

        for _ in range(n_purchases):
            data.append({
                "CustomerID": customer_id,
                "InvoiceDate": current_date,
                "Amount": np.random.uniform(10, 100),
            })
            current_date += timedelta(days=np.random.randint(15, 45))

    return pd.DataFrame(data)


@pytest.fixture
def sample_csv(tmp_path: Path, sample_transactions: pd.DataFrame) -> Path:
    """Create a temporary CSV file with sample transactions."""
    csv_path = tmp_path / "transactions.csv"
    sample_transactions.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def config_dict() -> dict:
    """Sample configuration dictionary."""
    return {
        "data": {
            "input_path": "transactions.csv",
            "customer_col": "CustomerID",
            "date_col": "InvoiceDate",
            "amount_col": "Amount",
        },
        "model": {
            "random_state": 42,
            "n_estimators": 10,  # Small for fast tests
        },
        "training": {
            "backtest_folds": 2,
            "use_mlflow": False,  # Disable for tests
        },
        "output": {
            "model_dir": "models",
            "report_path": "reports/at_risk.csv",
        },
        "prediction": {
            "lapse_threshold_days": 60,
            "risk_ratio_threshold": 1.0,
        },
    }


@pytest.fixture
def config_yaml(tmp_path: Path, config_dict: dict, sample_csv: Path) -> Path:
    """Create a temporary YAML config file."""
    import yaml

    config_dict["data"]["input_path"] = str(sample_csv)
    config_dict["output"]["model_dir"] = str(tmp_path / "models")
    config_dict["output"]["report_path"] = str(tmp_path / "reports" / "at_risk.csv")

    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f)

    return config_path
