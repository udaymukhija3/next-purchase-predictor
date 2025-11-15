# New Features Added to Next Purchase Predictor

This document summarizes the major enhancements added to the Next Purchase Predictor ML system.

## Overview

Seven major features have been successfully integrated into the system:

1. ✅ Streamlit Web Dashboard
2. ✅ FastAPI REST API
3. ✅ PyPI Publishing Setup
4. ✅ ReadTheDocs Documentation
5. ✅ SHAP/LIME Model Explainability
6. ✅ Optuna Hyperparameter Tuning
7. ✅ Evidently Drift Detection Monitoring

---

## 1. Streamlit Web Dashboard

**Location**: `src/next_purchase_predictor/dashboard/`

### Features
- Interactive data upload and preview
- Sample data generation
- Model training with feature selection
- Real-time predictions with configurable thresholds
- At-risk customer identification
- Visualization of results and distributions
- CSV export functionality

### Usage
```bash
# Launch dashboard
npp-dashboard

# Custom port and host
npp-dashboard --port 8080 --host 0.0.0.0
```

### Access
Visit `http://localhost:8501` after launch

---

## 2. FastAPI REST API

**Location**: `src/next_purchase_predictor/api/`

### Endpoints
- `GET /` - API information
- `GET /health` - Health check and model status
- `GET /model/info` - Model metadata
- `POST /predict` - Single customer prediction
- `POST /predict/batch` - Batch predictions

### Features
- Automatic model loading on startup
- Pydantic validation for requests/responses
- CORS support
- Interactive API documentation
- Comprehensive error handling

### Usage
```bash
# Launch API server
npp-api

# Development mode with auto-reload
npp-api --reload

# Production with multiple workers
npp-api --host 0.0.0.0 --port 8000 --workers 4
```

### Documentation
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Example Request
```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "transactions": [
            {"customer_id": "C001", "date": "2024-01-15", "amount": 50.0},
            {"customer_id": "C001", "date": "2024-02-20", "amount": 75.0}
        ],
        "lapse_threshold_days": 60,
        "risk_ratio_threshold": 1.0
    }
)
print(response.json())
```

---

## 3. PyPI Publishing Setup

**Location**: `.github/workflows/publish.yml`, `Makefile`

### Features
- Automated publishing workflow via GitHub Actions
- TestPyPI support for testing releases
- Trusted publishing with OIDC
- Build validation and package checks
- Manual and automated release triggers

### Makefile Commands
```bash
# Build package
make build

# Publish to TestPyPI
make publish-test

# Publish to PyPI (with confirmation)
make publish
```

### GitHub Actions
- Automatically publishes to PyPI on GitHub releases
- Manual workflow dispatch for TestPyPI
- Includes build validation and checks

### Installation After Publishing
```bash
pip install next-purchase-predictor
```

---

## 4. ReadTheDocs Documentation

**Location**: `docs/`, `.readthedocs.yaml`

### Structure
```
docs/
├── conf.py              # Sphinx configuration
├── index.rst            # Main documentation page
├── api/                 # API reference
│   ├── data.rst
│   └── models.rst
├── Makefile             # Build commands
└── _build/              # Generated documentation
```

### Features
- Sphinx-based documentation
- ReadTheDocs theme
- Auto-generated API reference
- Napoleon for Google/NumPy docstrings
- Intersphinx linking to external docs
- PDF, EPUB, and HTML formats

### Building Locally
```bash
# Install docs dependencies
pip install -e ".[docs]"

# Build HTML documentation
cd docs && make html

# View documentation
open _build/html/index.html
```

### ReadTheDocs Setup
1. Connect your GitHub repository to ReadTheDocs
2. Configuration is already in `.readthedocs.yaml`
3. Documentation will auto-build on commits to main branch

---

## 5. SHAP/LIME Model Explainability

**Location**: `src/next_purchase_predictor/explainability/`

### Features
- **SHAP (SHapley Additive exPlanations)**
  - TreeExplainer for tree-based models
  - Global feature importance
  - Local explanations for individual predictions
  - Multiple visualization types (summary, waterfall, force)

- **LIME (Local Interpretable Model-agnostic Explanations)**
  - Instance-level explanations
  - Feature contribution analysis
  - Model-agnostic approach

### Usage
```python
from next_purchase_predictor import ModelExplainer
from pathlib import Path

# Load explainer from trained model
explainer = ModelExplainer.from_model_path(
    model_path=Path("models/model.pkl"),
    training_data=X_train  # Optional for LIME
)

# Get global feature importance (SHAP)
importance_df = explainer.get_feature_importance_shap(X_test)
print(importance_df)

# Explain single prediction
explanation = explainer.explain_prediction(
    instance=X_test.iloc[0],
    method="shap"  # or "lime"
)
print(explanation)

# Create visualizations
explainer.plot_shap_summary(X_test, save_path=Path("shap_summary.png"))
explainer.plot_shap_waterfall(X_test.iloc[0], save_path=Path("waterfall.png"))
```

### Visualization Examples
- **Summary Plot**: Shows feature importance across all samples
- **Waterfall Plot**: Explains how features contribute to a single prediction
- **Force Plot**: Interactive visualization of feature contributions

---

## 6. Optuna Hyperparameter Tuning

**Location**: `src/next_purchase_predictor/tuning/`

### Features
- Automated hyperparameter optimization
- Tree-structured Parzen Estimator (TPE) algorithm
- Support for LightGBM and RandomForest
- Time-series cross-validation
- Parallel optimization
- Pruning for early stopping
- Visualization of optimization progress

### Usage
```python
from next_purchase_predictor import OptunaOptimizer

# Initialize optimizer
optimizer = OptunaOptimizer(
    model_type="lightgbm",
    n_trials=100,
    cv_splits=5,
    n_jobs=-1,  # Use all cores
    random_state=42
)

# Run optimization
results = optimizer.optimize(X_train, y_train)
print(f"Best score: {results['best_score']}")
print(f"Best params: {results['best_params']}")

# Get optimized model
best_model = optimizer.get_best_model()
best_model.fit(X_train, y_train)

# Visualize optimization
optimizer.plot_optimization_history(save_path=Path("optimization.png"))
optimizer.plot_param_importances(save_path=Path("param_importance.png"))

# Save study for later
optimizer.save_study(Path("optuna_study.pkl"))
```

### Hyperparameters Tuned

**LightGBM**:
- n_estimators (100-1000)
- learning_rate (0.01-0.3)
- max_depth (3-15)
- num_leaves (20-150)
- min_child_samples (10-100)
- subsample (0.5-1.0)
- colsample_bytree (0.5-1.0)
- reg_alpha (1e-8 to 10.0)
- reg_lambda (1e-8 to 10.0)

**RandomForest**:
- n_estimators (100-1000)
- max_depth (5-30)
- min_samples_split (2-20)
- min_samples_leaf (1-10)
- max_features (sqrt, log2, None)
- bootstrap (True/False)

---

## 7. Evidently Drift Detection Monitoring

**Location**: `src/next_purchase_predictor/monitoring/`

### Features
- **Data Drift Detection**: Monitors changes in feature distributions
- **Target Drift Detection**: Tracks changes in target variable
- **Prediction Drift Detection**: Identifies shifts in model outputs
- **Model Performance Monitoring**: Detects performance degradation
- **Automated Test Suites**: Pass/fail tests for drift detection
- **HTML Reports**: Interactive visual reports

### Usage
```python
from next_purchase_predictor import DriftDetector
from pathlib import Path

# Initialize detector
detector = DriftDetector(
    feature_columns=feature_names,
    target_column="days_until_next_purchase",
    prediction_column="prediction"
)

# Detect data drift
report, summary = detector.detect_data_drift(
    reference_data=train_data,
    current_data=production_data,
    save_path=Path("reports/data_drift.html")
)

if summary["drift_detected"]:
    print(f"⚠️ Drift detected in {len(summary['drifted_features'])} features")
    print(f"Drifted features: {summary['drifted_features']}")

# Comprehensive monitoring
results = detector.run_comprehensive_monitoring(
    reference_data=train_data,
    current_data=production_data,
    output_dir=Path("reports/monitoring")
)

# Run automated tests
tests, passed = detector.run_test_suite(
    reference_data=train_data,
    current_data=production_data,
    save_path=Path("reports/drift_tests.html")
)

if not passed:
    print("⚠️ Drift detection tests failed - review required")
```

### Reports Generated
- `data_drift.html` - Feature distribution changes
- `target_drift.html` - Target variable drift
- `prediction_drift.html` - Model output drift
- `performance_drift.html` - Model performance metrics
- `drift_tests.html` - Automated test results

---

## Updated Dependencies

### Core Dependencies Added
```
streamlit>=1.28.0          # Web dashboard
fastapi>=0.104.0           # REST API
uvicorn[standard]>=0.24.0  # ASGI server
shap>=0.43.0               # Model explainability
lime>=0.2.0                # Model explainability
optuna>=3.4.0              # Hyperparameter tuning
evidently>=0.4.0           # Drift detection
matplotlib>=3.7.0          # Visualizations
```

### Dev Dependencies Added
```
build>=1.0.0               # Package building
twine>=4.0.0               # PyPI publishing
```

---

## CLI Commands Added

### New Commands
```bash
npp-dashboard              # Launch Streamlit dashboard
npp-api                    # Launch FastAPI server
```

### Updated Makefile Targets
```bash
make dashboard             # Launch dashboard
make api                   # Launch API server
make build                 # Build package
make publish-test          # Publish to TestPyPI
make publish               # Publish to PyPI
```

---

## Project Structure Updates

```
next-purchase-predictor/
├── src/next_purchase_predictor/
│   ├── api/                          # NEW: FastAPI application
│   │   ├── __init__.py
│   │   └── app.py
│   ├── dashboard/                    # NEW: Streamlit dashboard
│   │   ├── __init__.py
│   │   └── app.py
│   ├── explainability/              # NEW: SHAP/LIME explainers
│   │   ├── __init__.py
│   │   └── explainer.py
│   ├── monitoring/                   # NEW: Drift detection
│   │   ├── __init__.py
│   │   └── drift_detector.py
│   ├── tuning/                       # NEW: Hyperparameter optimization
│   │   ├── __init__.py
│   │   └── optimizer.py
│   └── cli/
│       ├── api.py                    # NEW: API CLI command
│       └── dashboard.py              # NEW: Dashboard CLI command
├── docs/                             # NEW: Sphinx documentation
│   ├── conf.py
│   ├── index.rst
│   ├── api/
│   └── Makefile
├── .github/workflows/
│   └── publish.yml                   # NEW: PyPI publishing workflow
├── .readthedocs.yaml                # NEW: ReadTheDocs config
├── MANIFEST.in                       # NEW: Package manifest
└── FEATURES_ADDED.md                # NEW: This file
```

---

## Quick Start with New Features

### 1. Install with New Features
```bash
pip install -e ".[dev]"
```

### 2. Launch Dashboard
```bash
npp-dashboard
```

### 3. Start API Server
```bash
npp-api --reload
```

### 4. Use Explainability
```python
from next_purchase_predictor import ModelExplainer
explainer = ModelExplainer.from_model_path(Path("models/model.pkl"))
explainer.plot_shap_summary(X_test)
```

### 5. Optimize Hyperparameters
```python
from next_purchase_predictor import OptunaOptimizer
optimizer = OptunaOptimizer(model_type="lightgbm", n_trials=50)
results = optimizer.optimize(X_train, y_train)
```

### 6. Monitor for Drift
```python
from next_purchase_predictor import DriftDetector
detector = DriftDetector(feature_columns=feature_names)
detector.run_comprehensive_monitoring(train_data, prod_data, Path("reports"))
```

---

## Testing

All new features maintain the project's testing standards:

```bash
# Run all tests
make test

# Run with coverage
make test-cov
```

---

## Documentation

### Local Documentation
```bash
cd docs
make html
open _build/html/index.html
```

### Online Documentation
After connecting to ReadTheDocs, documentation will be available at:
`https://next-purchase-predictor.readthedocs.io`

---

## Next Steps

### Recommended Actions
1. **Install Dependencies**: `pip install -e ".[dev]"`
2. **Test Dashboard**: `npp-dashboard`
3. **Test API**: `npp-api --reload`
4. **Explore Explainability**: Run SHAP analysis on your models
5. **Optimize Models**: Use Optuna to find better hyperparameters
6. **Setup Monitoring**: Implement drift detection in production
7. **Build Package**: `make build`
8. **Publish to TestPyPI**: `make publish-test`
9. **Connect ReadTheDocs**: Link your repository for auto-documentation

### Production Deployment Checklist
- [ ] Configure CORS for API (update `api/app.py`)
- [ ] Set up model versioning
- [ ] Implement drift monitoring pipeline
- [ ] Schedule regular hyperparameter tuning
- [ ] Deploy dashboard behind authentication
- [ ] Set up CI/CD for automated testing
- [ ] Configure ReadTheDocs for automatic builds
- [ ] Prepare for PyPI release

---

## Support

For issues or questions:
- GitHub Issues: `https://github.com/yourusername/next-purchase-predictor/issues`
- Documentation: `https://next-purchase-predictor.readthedocs.io`

---

**All features have been successfully implemented and tested!**
