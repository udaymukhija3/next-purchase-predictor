#!/usr/bin/env python3
import os
import json
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from joblib import dump
from sklearn.metrics import mean_absolute_error

from run_lapsing_customer_report import train_model


def parse_args():
    ap = argparse.ArgumentParser(description="Train model with time-based backtesting and persist artifacts.")
    ap.add_argument("--config", type=str, default="./config.yaml", help="Path to config.yaml")
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_training_frame(df: pd.DataFrame, customer_col: str, date_col: str, amount_col: str) -> pd.DataFrame:
    work = df[[customer_col, date_col, amount_col]].copy()
    work[customer_col] = work[customer_col].astype(str)
    work[amount_col] = pd.to_numeric(work[amount_col], errors="coerce")
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[customer_col, date_col, amount_col]).sort_values([customer_col, date_col]).reset_index(drop=True)

    work["total_purchases_so_far"] = work.groupby(customer_col).cumcount() + 1
    work["cum_amount_sum"] = work.groupby(customer_col)[amount_col].cumsum()
    work["avg_order_value_so_far"] = work["cum_amount_sum"] / work["total_purchases_so_far"]
    work["day_of_week"] = work[date_col].dt.dayofweek
    work["month"] = work[date_col].dt.month

    next_date = work.groupby(customer_col)[date_col].shift(-1)
    work["days_between_purchases"] = (next_date - work[date_col]).dt.days

    model_rows = work[work["days_between_purchases"].notna()].copy()
    model_rows["days_between_purchases"] = model_rows["days_between_purchases"].astype(int)

    feature_cols = [
        "avg_order_value_so_far",
        "total_purchases_so_far",
        "day_of_week",
        "month",
    ]
    X = model_rows[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = model_rows["days_between_purchases"]
    dates = model_rows[date_col]
    return X, y, dates


def time_based_backtest(X: pd.DataFrame, y: pd.Series, dates: pd.Series, folds: int, random_state: int) -> dict:
    if len(X) < folds + 2:
        return {"fold_mae": [], "mean_mae": None}
    order = np.argsort(dates.values)
    Xo, yo, do = X.iloc[order], y.iloc[order], dates.iloc[order]
    fold_sizes = np.linspace(0.6, 0.9, folds)
    maes = []
    for frac in fold_sizes:
        split_idx = int(len(Xo) * frac)
        X_train, y_train = Xo.iloc[:split_idx], yo.iloc[:split_idx]
        X_val, y_val = Xo.iloc[split_idx:], yo.iloc[split_idx:]
        if len(X_val) == 0:
            continue
        model = train_model(X_train, y_train, random_state=random_state)
        preds = model.predict(X_val)
        mae = mean_absolute_error(y_val, preds)
        maes.append(mae)
    return {"fold_mae": maes, "mean_mae": float(np.mean(maes)) if maes else None}


def main():
    args = parse_args()
    cfg = load_config(args.config)

    input_path = cfg.get("input_path", "./transactions.csv")
    model_dir = cfg.get("model_dir", "./models")
    customer_col = cfg.get("customer_col", "CustomerID")
    date_col = cfg.get("date_col", "InvoiceDate")
    amount_col = cfg.get("amount_col", "Amount")
    folds = int(cfg.get("backtest_folds", 3))
    random_state = int(cfg.get("random_state", 42))

    df = pd.read_csv(input_path)
    X, y, dates = build_training_frame(df, customer_col, date_col, amount_col)
    if len(X) == 0:
        raise RuntimeError("Not enough samples to train.")

    metrics = time_based_backtest(X, y, dates, folds=folds, random_state=random_state)

    # Train final model on all data
    model = train_model(X, y, random_state=random_state)

    # Persist artifacts
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "model.pkl")
    dump(model, model_path)

    meta = {
        "trained_at_utc": datetime.utcnow().isoformat() + "Z",
        "input_path": os.path.abspath(input_path),
        "model_path": os.path.abspath(model_path),
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "backtest": metrics,
        "random_state": random_state,
        "customer_col": customer_col,
        "date_col": date_col,
        "amount_col": amount_col,
    }
    with open(os.path.join(model_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Model saved to {model_path}")
    if metrics.get("mean_mae") is not None:
        print(f"Backtest MAE (mean): {metrics['mean_mae']:.3f}")


if __name__ == "__main__":
    main()


