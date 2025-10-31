#!/usr/bin/env python3
import os
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from joblib import load

from run_lapsing_customer_report import generate_report


def parse_args():
    ap = argparse.ArgumentParser(description="Load trained model and generate at-risk customer report.")
    ap.add_argument("--config", type=str, default="./config.yaml", help="Path to config.yaml")
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    input_path = cfg.get("input_path", "./transactions.csv")
    model_dir = cfg.get("model_dir", "./models")
    report_path = cfg.get("report_path", "./reports/at_risk_customers.csv")

    model_path = os.path.join(model_dir, "model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train.py first.")

    model = load(model_path)

    df = pd.read_csv(input_path)

    os.makedirs(os.path.dirname(os.path.abspath(report_path)) or ".", exist_ok=True)
    at_risk = generate_report(df, model, output_path=report_path)
    print(f"Report saved to {report_path} | rows={len(at_risk)}")


if __name__ == "__main__":
    main()


