# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-01-XX

### Added
- 🎉 Initial release of Next Purchase Predictor
- Production-grade ML pipeline with LightGBM and RandomForest models
- Comprehensive feature engineering with RFM and temporal patterns
- Pydantic-based data validation and configuration management
- MLflow integration for experiment tracking
- Structured logging with Rich console output
- Time-based backtesting for temporal data
- CLI tools (`npp-train`, `npp-predict`)
- Docker support with docker-compose
- Comprehensive test suite with pytest (>80% coverage)
- CI/CD pipeline with GitHub Actions
- Pre-commit hooks for code quality
- Sample data generation script
- Detailed documentation and API reference

### Features
- **Data Processing**
  - CSV transaction data loading
  - Automatic data validation and cleaning
  - Missing value handling
  - Data quality reporting

- **Feature Engineering**
  - Simple feature set (4 features)
  - Comprehensive feature set (14 features)
  - Rolling time windows (30/60/90 days)
  - Interpurchase gap statistics

- **Model Training**
  - LightGBM with fallback to RandomForest
  - Time-based cross-validation
  - Hyperparameter configuration
  - Model persistence with metadata

- **Prediction & Reporting**
  - At-risk customer identification
  - Risk score calculation
  - Risk category classification
  - CSV report generation

- **Developer Experience**
  - Type hints throughout codebase
  - Comprehensive test coverage
  - Code formatting (black, isort)
  - Linting (flake8)
  - Type checking (mypy)
  - Pre-commit hooks
  - Makefile for common tasks

- **Production Ready**
  - Docker containerization
  - MLflow tracking
  - Structured logging
  - Configuration validation
  - Error handling
  - CI/CD pipeline

## [Unreleased]

### Planned
- Web dashboard for monitoring
- REST API for real-time predictions
- Additional model algorithms (XGBoost, CatBoost)
- Automated hyperparameter tuning
- A/B testing framework
- Drift detection
- Model explainability (SHAP values)
