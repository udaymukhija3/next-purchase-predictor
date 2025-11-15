"""Configuration management using Pydantic for validation."""

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, field_validator

from next_purchase_predictor.utils.exceptions import ConfigurationError


class ModelConfig(BaseModel):
    """Model hyperparameters and training configuration."""

    random_state: int = Field(default=42, ge=0, description="Random seed for reproducibility")
    n_estimators: int = Field(default=500, ge=1, description="Number of boosting rounds")
    learning_rate: float = Field(default=0.05, gt=0, le=1, description="Learning rate")
    max_depth: int = Field(default=-1, description="Maximum tree depth (-1 for unlimited)")
    num_leaves: int = Field(default=64, ge=2, description="Maximum number of leaves")
    subsample: float = Field(default=0.8, gt=0, le=1, description="Row sampling rate")
    colsample_bytree: float = Field(
        default=0.8, gt=0, le=1, description="Feature sampling rate"
    )
    reg_alpha: float = Field(default=0.0, ge=0, description="L1 regularization")
    reg_lambda: float = Field(default=0.0, ge=0, description="L2 regularization")
    n_jobs: int = Field(default=-1, description="Number of parallel threads")


class DataConfig(BaseModel):
    """Data paths and column name configuration."""

    input_path: Path = Field(description="Path to input transactions CSV")
    customer_col: str = Field(default="CustomerID", description="Customer ID column name")
    date_col: str = Field(default="InvoiceDate", description="Transaction date column name")
    amount_col: str = Field(default="Amount", description="Transaction amount column name")

    @field_validator("input_path")
    @classmethod
    def validate_input_path(cls, v: Path) -> Path:
        """Validate that input path exists."""
        if not v.exists():
            raise ValueError(f"Input path does not exist: {v}")
        if not v.is_file():
            raise ValueError(f"Input path is not a file: {v}")
        return v


class TrainingConfig(BaseModel):
    """Training pipeline configuration."""

    backtest_folds: int = Field(
        default=3, ge=2, le=10, description="Number of time-based backtest folds"
    )
    test_size: float = Field(
        default=0.2, gt=0, lt=1, description="Validation split ratio for training"
    )
    use_mlflow: bool = Field(default=True, description="Whether to use MLflow tracking")
    mlflow_experiment_name: str = Field(
        default="next-purchase-predictor", description="MLflow experiment name"
    )


class OutputConfig(BaseModel):
    """Output paths configuration."""

    model_dir: Path = Field(default=Path("./models"), description="Directory for model artifacts")
    report_path: Path = Field(
        default=Path("./reports/at_risk_customers.csv"),
        description="Output path for at-risk report",
    )
    log_dir: Optional[Path] = Field(default=None, description="Directory for log files")

    @field_validator("model_dir", "log_dir")
    @classmethod
    def create_directory(cls, v: Optional[Path]) -> Optional[Path]:
        """Create directory if it doesn't exist."""
        if v is not None:
            v.mkdir(parents=True, exist_ok=True)
        return v


class PredictionConfig(BaseModel):
    """Prediction and risk scoring configuration."""

    lapse_threshold_days: int = Field(
        default=60, ge=1, description="Days threshold for at-risk flagging"
    )
    risk_ratio_threshold: float = Field(
        default=1.0, ge=0, description="Risk score threshold for at-risk flagging"
    )


class AppConfig(BaseModel):
    """Main application configuration combining all sub-configs."""

    data: DataConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    log_level: str = Field(default="INFO", description="Logging level")

    @classmethod
    def from_yaml(cls, path: Path) -> "AppConfig":
        """
        Load configuration from YAML file.

        Args:
            path: Path to YAML configuration file

        Returns:
            Validated AppConfig instance

        Raises:
            ConfigurationError: If configuration is invalid
        """
        try:
            with open(path, "r") as f:
                config_dict = yaml.safe_load(f)

            # Handle flat config structure (backward compatibility)
            if "data" not in config_dict:
                config_dict = {
                    "data": {
                        "input_path": config_dict.get("input_path", "./transactions.csv"),
                        "customer_col": config_dict.get("customer_col", "CustomerID"),
                        "date_col": config_dict.get("date_col", "InvoiceDate"),
                        "amount_col": config_dict.get("amount_col", "Amount"),
                    },
                    "model": {
                        "random_state": config_dict.get("random_state", 42),
                    },
                    "training": {
                        "backtest_folds": config_dict.get("backtest_folds", 3),
                    },
                    "output": {
                        "model_dir": config_dict.get("model_dir", "./models"),
                        "report_path": config_dict.get(
                            "report_path", "./reports/at_risk_customers.csv"
                        ),
                    },
                }

            return cls(**config_dict)
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration from {path}: {e}") from e

    def to_yaml(self, path: Path) -> None:
        """
        Save configuration to YAML file.

        Args:
            path: Path to save YAML configuration file
        """
        with open(path, "w") as f:
            # Convert to dict and handle Path objects
            config_dict = self.model_dump()

            def path_to_str(obj):
                if isinstance(obj, dict):
                    return {k: path_to_str(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [path_to_str(item) for item in obj]
                elif isinstance(obj, Path):
                    return str(obj)
                return obj

            config_dict = path_to_str(config_dict)
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
