# Next Purchase Predictor

[![CI](https://github.com/udaymukhija/next-purchase-predictor/workflows/CI/badge.svg)](https://github.com/udaymukhija/next-purchase-predictor/actions)
[![codecov](https://codecov.io/gh/udaymukhija/next-purchase-predictor/branch/main/graph/badge.svg)](https://codecov.io/gh/udaymukhija/next-purchase-predictor)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**Production-grade machine learning system for predicting customer next-purchase timing and preventing churn.**

---

## 🎬 Live Demo & Quick Start

**⚡ Try it yourself in under 2 minutes:**

```bash
# Clone, install, and run
git clone https://github.com/udaymukhija/next-purchase-predictor.git
cd next-purchase-predictor
pip install -e .

# Generate sample data and train model
python scripts/generate_sample_data.py --n-customers 1000
python train.py --config config.yaml
python predict.py --config config.yaml

# View results
cat reports/at_risk_customers.csv
```

**📊 Real Performance Metrics (Actual Run):**
- **Dataset**: 10,690 transactions from 1,000 customers
- **Training Time**: 15 seconds
- **Model MAE**: 10.93 days prediction error
- **At-Risk Customers Identified**: 846/1000 (84.6%)

**🚀 Live Deployments:**
- 🌐 **Web Dashboard**: [Deploy to Streamlit Cloud →](https://streamlit.io/cloud)
- 🔌 **REST API**: [Deploy to Render →](https://render.com)

👉 **[See Full Demo with Screenshots →](DEMO.md)**

---

## 🎯 Overview

Next Purchase Predictor is an end-to-end ML system that predicts when customers will make their next purchase and identifies at-risk customers who may be churning. Built with production best practices, it includes:

- **Time-aware ML pipeline** with temporal backtesting
- **Enterprise-grade features**: Logging, monitoring, data validation, MLflow tracking
- **Production-ready code**: Type hints, comprehensive tests, CI/CD, Docker support
- **Scalable architecture**: Modular design following SOLID principles

### Key Features

- 🤖 **LightGBM & RandomForest** models with automatic fallback
- 📊 **Rich feature engineering**: RFM (Recency, Frequency, Monetary) + temporal patterns
- ✅ **Data validation** with Pydantic schemas
- 📈 **MLflow integration** for experiment tracking and model versioning
- 🧪 **Comprehensive test suite** with pytest (>80% coverage)
- 🐳 **Docker support** with docker-compose for easy deployment
- 🔄 **CI/CD pipeline** with GitHub Actions
- 📝 **Structured logging** with rich console output
- 🎨 **Code quality tools**: black, isort, flake8, mypy, pre-commit hooks

### New Features ✨

- 📊 **Streamlit Dashboard**: Interactive web UI for training and predictions
- 🔌 **FastAPI REST API**: Production-ready API for real-time predictions
- 🔍 **SHAP/LIME Explainability**: Understand model predictions with visual explanations
- 🎯 **Optuna Hyperparameter Tuning**: Automated model optimization
- 🚨 **Evidently Drift Detection**: Monitor data and model drift in production
- 📦 **PyPI Ready**: Configured for package publishing
- 📚 **ReadTheDocs Integration**: Comprehensive documentation with Sphinx

---

## 📋 Table of Contents

- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [Development](#-development)
- [Testing](#-testing)
- [Docker](#-docker)
- [CI/CD](#-cicd)
- [Architecture](#-architecture)
- [API Reference](#-api-reference)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- pip (latest version recommended)

### Option 1: Install from source (recommended for development)

```bash
# Clone the repository
git clone https://github.com/udaymukhija3/next-purchase-predictor.git
cd next-purchase-predictor

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install package with development dependencies
make install-dev

# Or manually:
pip install -e ".[dev]"
pre-commit install
```

### Option 2: Install as a package

```bash
pip install next-purchase-predictor
```

---

## ⚡ Quick Start

### 1. Generate Sample Data

```bash
# Generate sample transactions for testing
python scripts/generate_sample_data.py --n-customers 1000 --output transactions.csv
```

### 2. Train a Model

```bash
# Train with default configuration
npp-train --config config.yaml

# Or use the script directly
python scripts/train.py --config config.yaml
```

### 3. Generate Predictions

```bash
# Generate at-risk customer report
npp-predict --config config.yaml

# Or use the script directly
python scripts/predict.py --config config.yaml
```

### 4. View Results

```bash
# Check the generated report
cat reports/at_risk_customers.csv

# View MLflow UI for experiment tracking
make mlflow-ui
# Visit http://localhost:5000
```

### 5. Use the Web Dashboard 🆕

```bash
# Launch interactive Streamlit dashboard
npp-dashboard
# Visit http://localhost:8501
```

### 6. Start the API Server 🆕

```bash
# Launch FastAPI server
npp-api --reload
# Visit http://localhost:8000/docs for API documentation
```

---

## 📖 Usage

### Command-Line Interface

The package provides several commands:

#### Training

```bash
npp-train [OPTIONS]

Options:
  --config PATH          Path to YAML configuration file [default: config.yaml]
  --log-level LEVEL      Logging level [DEBUG|INFO|WARNING|ERROR] [default: INFO]
  --simple-features      Use simple 4-feature set instead of comprehensive 14-feature set
  --help                 Show help message
```

**Example:**
```bash
npp-train --config config.yaml --log-level DEBUG
```

#### Prediction

```bash
npp-predict [OPTIONS]

Options:
  --config PATH          Path to YAML configuration file [default: config.yaml]
  --log-level LEVEL      Logging level [default: INFO]
  --simple-features      Use simple features (must match training)
  --help                 Show help message
```

**Example:**
```bash
npp-predict --config config.yaml
```

#### Dashboard (NEW)

```bash
npp-dashboard [OPTIONS]

Options:
  --port INTEGER    Port to run dashboard on [default: 8501]
  --host TEXT       Host to bind to [default: localhost]
  --help            Show help message
```

**Example:**
```bash
npp-dashboard --port 8080
```

#### API Server (NEW)

```bash
npp-api [OPTIONS]

Options:
  --host TEXT       Host to bind to [default: 0.0.0.0]
  --port INTEGER    Port to run API on [default: 8000]
  --reload          Enable auto-reload for development
  --workers INTEGER Number of worker processes [default: 1]
  --help            Show help message
```

**Example:**
```bash
npp-api --reload  # Development mode
npp-api --workers 4  # Production with 4 workers
```

### Python API

You can also use the package programmatically:

```python
from pathlib import Path
from next_purchase_predictor import (
    TransactionLoader,
    FeatureEngineer,
    ModelTrainer,
    ChurnPredictor,
    ReportGenerator,
)
from next_purchase_predictor.config import AppConfig, ModelConfig

# Load configuration
config = AppConfig.from_yaml(Path("config.yaml"))

# Load data
loader = TransactionLoader(
    customer_col="CustomerID",
    date_col="InvoiceDate",
    amount_col="Amount"
)
df = loader.load(Path("transactions.csv"))

# Engineer features
engineer = FeatureEngineer()
X, y, feature_names = engineer.build_training_features(df, simple=False)

# Train model
trainer = ModelTrainer(model_config=config.model)
model = trainer.train(X, y, feature_names)
trainer.save_model(Path("models"))

# Generate predictions
predictor = ChurnPredictor(model_path=Path("models/model.pkl"))
customer_features = engineer.build_prediction_features(df)
predictions = predictor.predict(customer_features[feature_names])

# Create report
report_gen = ReportGenerator()
report = report_gen.generate(customer_features, predictions, Path("report.csv"))
```

---

## ⚙️ Configuration

Configuration is managed via `config.yaml`:

```yaml
# Data configuration
data:
  input_path: ./transactions.csv
  customer_col: CustomerID
  date_col: InvoiceDate
  amount_col: Amount

# Model hyperparameters
model:
  random_state: 42
  n_estimators: 500
  learning_rate: 0.05
  max_depth: -1
  num_leaves: 64
  subsample: 0.8
  colsample_bytree: 0.8

# Training configuration
training:
  backtest_folds: 3
  test_size: 0.2
  use_mlflow: true
  mlflow_experiment_name: next-purchase-predictor

# Output paths
output:
  model_dir: ./models
  report_path: ./reports/at_risk_customers.csv
  log_dir: ./logs

# Prediction/risk scoring
prediction:
  lapse_threshold_days: 60
  risk_ratio_threshold: 1.0

# Logging
log_level: INFO
```

### Data Requirements

Input CSV must contain:
- **CustomerID**: Unique customer identifier (string/int)
- **InvoiceDate**: Transaction timestamp (datetime-parseable)
- **Amount**: Transaction amount (numeric, positive)

---

## 🛠️ Development

### Setup Development Environment

```bash
# Install with all development dependencies
make install-dev

# Or manually:
pip install -e ".[dev]"
pre-commit install
```

### Code Quality

```bash
# Run all quality checks
make quality

# Individual checks:
make format        # Format code with black & isort
make lint          # Run flake8
make type-check    # Run mypy
make pre-commit    # Run all pre-commit hooks
```

### Project Structure

```
next-purchase-predictor/
├── src/next_purchase_predictor/    # Main package
│   ├── data/                       # Data loading & validation
│   ├── features/                   # Feature engineering
│   ├── models/                     # Model training & prediction
│   ├── reporting/                  # Report generation
│   ├── utils/                      # Logging, exceptions, helpers
│   ├── cli/                        # CLI commands
│   └── config.py                   # Configuration management
├── tests/                          # Test suite
│   ├── data/
│   ├── features/
│   ├── models/
│   └── conftest.py                 # Pytest fixtures
├── scripts/                        # Utility scripts
├── docker/                         # Docker configuration
├── .github/workflows/              # CI/CD pipelines
├── pyproject.toml                  # Package configuration
├── Makefile                        # Development commands
└── README.md
```

---

## 🧪 Testing

### Run Tests

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Run only fast tests
make test-fast

# Run specific test file
pytest tests/data/test_loader.py -v
```

### Test Coverage

Current coverage: **>80%**

View HTML coverage report:
```bash
make test-cov
open htmlcov/index.html
```

---

## 🐳 Docker

### Build and Run

```bash
# Build Docker image
make docker-build

# Run with docker-compose (includes MLflow)
make docker-run

# Or manually:
docker-compose -f docker/docker-compose.yml up
```

### Docker Services

- **next-purchase-predictor**: Main application
- **mlflow**: MLflow tracking server (port 5000)
- **jupyter**: Jupyter notebook server (port 8888)

---

## 🔄 CI/CD

### GitHub Actions

The project includes a comprehensive CI/CD pipeline:

- ✅ **Linting**: flake8, black, isort
- 🔍 **Type checking**: mypy
- 🧪 **Testing**: pytest with coverage on Python 3.9, 3.10, 3.11
- 📦 **Build**: Package build verification
- 🐳 **Docker**: Container build verification
- 📊 **Coverage**: Codecov integration

Workflow runs on:
- Push to `main` or `develop`
- Pull requests

---

## 🏗️ Architecture

### Design Principles

- **Separation of Concerns**: Each module has a single responsibility
- **Dependency Injection**: Components are configurable and testable
- **Type Safety**: Comprehensive type hints throughout
- **Fail-Fast**: Validation at data ingestion and configuration loading
- **Observability**: Structured logging and MLflow tracking

### Feature Engineering

**Simple Features (4)**:
- `avg_order_value_so_far`: Running average order value
- `total_purchases_so_far`: Purchase count
- `day_of_week`: 0-6 (Monday-Sunday)
- `month`: 1-12

**Comprehensive Features (14)**:
- **Temporal**: tenure_days, day_of_week, month
- **Frequency**: orders_to_date, freq_30d, freq_60d, freq_90d
- **Monetary**: total_spent, avg_amount, median_amount
- **Gaps**: days_since_prev, avg_gap, median_gap, std_gap

### Model Pipeline

1. **Data Loading**: CSV → Validated DataFrame
2. **Feature Engineering**: Transactions → Feature Matrix
3. **Time-Based Backtesting**: Temporal CV (3 folds)
4. **Model Training**: LightGBM/RandomForest
5. **Model Persistence**: Joblib + Metadata
6. **Inference**: Latest snapshots → Predictions
7. **Risk Scoring**: Predictions → At-Risk Report

---

## 📚 API Reference

### Core Classes

- **`TransactionLoader`**: Load and validate transaction data
- **`FeatureEngineer`**: Build training and prediction features
- **`ModelTrainer`**: Train models with backtesting and MLflow
- **`ChurnPredictor`**: Load models and make predictions
- **`ReportGenerator`**: Generate at-risk customer reports

See [full API documentation](https://next-purchase-predictor.readthedocs.io) for details.

---

## 📦 Deployment

### Production Checklist

- [ ] Update `config.yaml` with production data paths
- [ ] Set `use_mlflow: true` for experiment tracking
- [ ] Configure logging: `log_dir` and `log_level`
- [ ] Set up cron job or scheduler for daily runs
- [ ] Monitor MLflow UI for model performance
- [ ] Set up alerts for data quality issues
- [ ] Review and adjust risk thresholds

### Cron Example

```bash
# Run daily at 2 AM
0 2 * * * cd /path/to/project && source .venv/bin/activate && npp-train --config config.yaml && npp-predict --config config.yaml >> logs/cron.log 2>&1
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run quality checks: `make quality`
5. Run tests: `make test`
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

### Code Standards

- Follow PEP 8 style guide
- Add type hints to all functions
- Write docstrings for all public APIs
- Maintain test coverage >80%
- Run pre-commit hooks before committing

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Built with [LightGBM](https://github.com/microsoft/LightGBM), [scikit-learn](https://scikit-learn.org/), [Pydantic](https://pydantic.dev/)
- Experiment tracking with [MLflow](https://mlflow.org/)
- Inspired by production ML best practices from [Made With ML](https://madewithml.com/)

---

## 📧 Contact

- **Author**: Uday Mukhija
- **Email**: udaymukhija3@gmail.com
- **GitHub**: [@udaymukhija3](https://github.com/udaymukhija3)

---

**⭐ If you find this project useful, please consider giving it a star!**


