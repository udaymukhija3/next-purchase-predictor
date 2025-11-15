"""Training CLI script."""

import sys
from pathlib import Path
from typing import Optional

import click
import pandas as pd

from next_purchase_predictor.config import AppConfig
from next_purchase_predictor.data.loader import TransactionLoader
from next_purchase_predictor.features.engineering import FeatureEngineer
from next_purchase_predictor.models.trainer import ModelTrainer
from next_purchase_predictor.utils.logging_config import get_logger, setup_logging

logger = get_logger(__name__)


@click.command()
@click.option(
    "--config",
    type=click.Path(exists=True, path_type=Path),
    default=Path("config.yaml"),
    help="Path to configuration YAML file",
)
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    default="INFO",
    help="Logging level",
)
@click.option(
    "--simple-features",
    is_flag=True,
    default=False,
    help="Use simple feature set (4 features) instead of comprehensive (14 features)",
)
def main(config: Path, log_level: str, simple_features: bool) -> None:
    """
    Train a next-purchase prediction model with time-based backtesting.

    Loads transaction data, engineers features, performs time-based backtesting,
    and trains a final model on all available data. Model artifacts and metadata
    are saved to the specified directory.

    Example:
        npp-train --config config.yaml
        npp-train --config config.yaml --simple-features
    """
    # Setup logging
    setup_logging(level=log_level)
    logger.info("=" * 80)
    logger.info("Next Purchase Predictor - Model Training")
    logger.info("=" * 80)

    try:
        # Load configuration
        logger.info(f"Loading configuration from: {config}")
        cfg = AppConfig.from_yaml(config)

        # Initialize components
        loader = TransactionLoader(
            customer_col=cfg.data.customer_col,
            date_col=cfg.data.date_col,
            amount_col=cfg.data.amount_col,
        )

        engineer = FeatureEngineer(
            customer_col=cfg.data.customer_col,
            date_col=cfg.data.date_col,
            amount_col=cfg.data.amount_col,
        )

        trainer = ModelTrainer(
            model_config=cfg.model,
            use_mlflow=cfg.training.use_mlflow,
            mlflow_experiment_name=cfg.training.mlflow_experiment_name,
        )

        # Load and validate data
        logger.info("Loading transaction data...")
        df = loader.load(cfg.data.input_path, validate=True)

        # Display data quality report
        quality_report = loader.get_quality_report()
        if quality_report:
            logger.info(f"Data quality: {quality_report.valid_rows}/{quality_report.total_rows} valid rows")
            logger.info(
                f"Date range: {quality_report.date_range_start.date()} to "
                f"{quality_report.date_range_end.date()}"
            )
            logger.info(f"Unique customers: {quality_report.customers_count}")

        # Engineer features
        logger.info("Engineering features...")
        X, y, feature_names = engineer.build_training_features(df, simple=simple_features)

        if len(X) == 0:
            logger.error("No training samples available. Need at least 2 purchases per customer.")
            sys.exit(1)

        logger.info(f"Training dataset: {len(X)} samples, {len(feature_names)} features")
        logger.info(f"Features: {', '.join(feature_names)}")
        logger.info(f"Target range: min={y.min():.1f}, max={y.max():.1f}, mean={y.mean():.1f} days")

        # Time-based backtesting
        logger.info("Running time-based backtesting...")
        dates = df.loc[X.index, cfg.data.date_col]
        backtest_results = trainer.time_based_backtest(
            X, y, dates, n_folds=cfg.training.backtest_folds
        )

        # Train final model
        logger.info("Training final model on all data...")
        model = trainer.train(X, y, feature_names=feature_names)

        # Save model and metadata
        logger.info("Saving model artifacts...")
        metadata = {
            "input_path": str(cfg.data.input_path.absolute()),
            "n_rows": len(X),
            "backtest": backtest_results,
            "customer_col": cfg.data.customer_col,
            "date_col": cfg.data.date_col,
            "amount_col": cfg.data.amount_col,
            "feature_set": "simple" if simple_features else "comprehensive",
        }

        model_path, metadata_path = trainer.save_model(cfg.output.model_dir, metadata=metadata)

        # Summary
        logger.info("=" * 80)
        logger.info("Training Complete!")
        logger.info(f"Model saved to: {model_path}")
        logger.info(f"Metadata saved to: {metadata_path}")
        if backtest_results.get("mean_mae"):
            logger.info(f"Backtest Mean MAE: {backtest_results['mean_mae']:.3f} days")
        logger.info("=" * 80)

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
