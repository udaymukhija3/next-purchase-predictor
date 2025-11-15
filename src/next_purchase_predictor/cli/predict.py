"""Prediction CLI script."""

import sys
from pathlib import Path

import click

from next_purchase_predictor.config import AppConfig
from next_purchase_predictor.data.loader import TransactionLoader
from next_purchase_predictor.features.engineering import FeatureEngineer
from next_purchase_predictor.models.predictor import ChurnPredictor
from next_purchase_predictor.reporting.generator import ReportGenerator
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
    help="Use simple feature set (must match training)",
)
def main(config: Path, log_level: str, simple_features: bool) -> None:
    """
    Generate at-risk customer predictions using a trained model.

    Loads the trained model, processes transaction data, generates predictions,
    and creates an at-risk customer report with risk scores and categories.

    Example:
        npp-predict --config config.yaml
        npp-predict --config config.yaml --simple-features
    """
    # Setup logging
    setup_logging(level=log_level)
    logger.info("=" * 80)
    logger.info("Next Purchase Predictor - Prediction & Reporting")
    logger.info("=" * 80)

    try:
        # Load configuration
        logger.info(f"Loading configuration from: {config}")
        cfg = AppConfig.from_yaml(config)

        # Check if model exists
        model_path = cfg.output.model_dir / "model.pkl"
        if not model_path.exists():
            logger.error(
                f"Model not found at {model_path}. "
                "Please run training first: npp-train --config config.yaml"
            )
            sys.exit(1)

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

        predictor = ChurnPredictor(model_path=model_path)

        report_gen = ReportGenerator(
            lapse_threshold_days=cfg.prediction.lapse_threshold_days,
            risk_ratio_threshold=cfg.prediction.risk_ratio_threshold,
            customer_col=cfg.data.customer_col,
            date_col=cfg.data.date_col,
        )

        # Display model info
        model_info = predictor.get_model_info()
        logger.info(f"Loaded model: {model_info.get('model_type', 'Unknown')}")
        if model_info.get("metadata"):
            logger.info(f"Model trained: {model_info['metadata'].get('trained_at_utc', 'Unknown')}")
            logger.info(f"Features: {model_info['metadata'].get('n_features', 'N/A')}")

        # Load and validate data
        logger.info("Loading transaction data...")
        df = loader.load(cfg.data.input_path, validate=True)

        quality_report = loader.get_quality_report()
        if quality_report:
            logger.info(f"Processing {quality_report.customers_count} unique customers")

        # Engineer prediction features
        logger.info("Engineering prediction features...")
        customer_features = engineer.build_prediction_features(df, simple=simple_features)

        # Get feature columns for prediction
        if simple_features:
            feature_cols = [
                "avg_order_value_so_far",
                "total_purchases_so_far",
                "day_of_week",
                "month",
            ]
        else:
            feature_cols = [
                "days_since_prev",
                "tenure_days",
                "orders_to_date",
                "day_of_week",
                "month",
                "freq_30d",
                "freq_60d",
                "freq_90d",
                "total_spent_to_date",
                "avg_amount_to_date",
                "median_amount_to_date",
                "avg_gap_days_to_date",
                "median_gap_days_to_date",
                "std_gap_days_to_date",
            ]

        X = customer_features[feature_cols]

        # Make predictions
        logger.info(f"Generating predictions for {len(X)} customers...")
        predictions = predictor.predict(X)

        # Generate report
        logger.info("Creating at-risk customer report...")
        report = report_gen.generate(
            customer_features=customer_features,
            predictions=predictions,
            output_path=cfg.output.report_path,
        )

        # Summary statistics
        stats = report_gen.generate_summary_stats(report)
        logger.info("=" * 80)
        logger.info("Prediction Complete!")
        logger.info(f"Report saved to: {cfg.output.report_path}")
        logger.info(f"Total customers: {stats['total_customers']}")
        logger.info(
            f"At-risk customers: {stats['at_risk_customers']} "
            f"({stats['at_risk_percentage']:.1f}%)"
        )
        logger.info(f"Avg days since last purchase: {stats['avg_days_since_last_purchase']:.1f}")
        logger.info(f"Avg predicted days until next: {stats['avg_predicted_days']:.1f}")

        if "risk_category_breakdown" in stats:
            logger.info("\nRisk Category Breakdown:")
            for category, count in stats["risk_category_breakdown"].items():
                logger.info(f"  {category}: {count}")

        logger.info("=" * 80)

    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
