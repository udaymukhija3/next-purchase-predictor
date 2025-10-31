## Next-Purchase Predictor (Batch E2E System)

This repository provides a minimal end-to-end batch ML system to predict a customer's days-until-next-purchase and to generate a daily "at-risk" customers report.

### Components
- `run_lapsing_customer_report.py`: all-in-one script (quick start) and shared functions.
- `train.py`: trains a model with time-based backtesting and saves artifacts under `models/`.
- `predict.py`: loads the saved model and writes `reports/at_risk_customers.csv`.
- `config.yaml`: paths and basic config.
- `requirements.txt`: Python dependencies.

### Data Contract
Input CSV must contain the following case-sensitive columns:
- `CustomerID`: identifier
- `InvoiceDate`: parseable datetime string
- `Amount`: numeric transaction amount

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration
Edit `config.yaml` to set paths and parameters:
- `input_path`: path to transactions CSV
- `model_dir`: directory to save model artifacts
- `report_path`: output path for the at-risk report

### Train
```bash
python train.py --config ./config.yaml
```
Artifacts:
- `models/model.pkl`: trained model
- `models/metadata.json`: metadata including backtest MAE

### Predict / Generate Report
```bash
python predict.py --config ./config.yaml
```
Output:
- `reports/at_risk_customers.csv`

### Schedule (cron)
Run daily at 2am:
```
0 2 * * * /usr/bin/env bash -lc 'cd "$(dirname /absolute/path/to/config.yaml)" && source .venv/bin/activate && python train.py --config ./config.yaml && python predict.py --config ./config.yaml >> cron.log 2>&1'
```

### Quick Start (single script)
You can also run the one-shot pipeline:
```bash
python run_lapsing_customer_report.py --input_path ./transactions.csv --output_path ./reports/at_risk_customers.csv
```


