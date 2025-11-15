"""Custom exceptions for the Next Purchase Predictor system."""


class NextPurchasePredictorError(Exception):
    """Base exception for all Next Purchase Predictor errors."""

    pass


class DataValidationError(NextPurchasePredictorError):
    """Raised when data validation fails."""

    pass


class FeatureEngineeringError(NextPurchasePredictorError):
    """Raised when feature engineering fails."""

    pass


class ModelTrainingError(NextPurchasePredictorError):
    """Raised when model training fails."""

    pass


class ModelLoadError(NextPurchasePredictorError):
    """Raised when model loading fails."""

    pass


class ReportGenerationError(NextPurchasePredictorError):
    """Raised when report generation fails."""

    pass


class ConfigurationError(NextPurchasePredictorError):
    """Raised when configuration is invalid."""

    pass
