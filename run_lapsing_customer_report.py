#!/usr/bin/env python3
"""
Run a full end-to-end ML pipeline to predict days until next purchase
and generate a daily report of at-risk customers.

Expected input CSV schema (configurable via CLI):
 - customer_id (string/int)
 - transaction_date (date/datetime, parseable)
 - amount (float)

Usage examples:
  python run_lapsing_customer_report.py \
    --input_path ./transactions.csv \
    --output_path ./at_risk_customers.csv \
    --lapse_threshold_days 60

Notes:
 - The script creates features based on customers' purchase history.
 - It trains a LightGBM regressor (falls back to RandomForest if LightGBM is unavailable).
 - It predicts per-customer expected days until next purchase from their latest snapshot.
 - It flags customers as at-risk if they appear overdue or exceed the lapse threshold.
"""

import argparse
import sys
import os
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False
    warnings.warn(
        "lightgbm not available; falling back to RandomForestRegressor. "
        "Install lightgbm for best results.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train model to predict days_until_next_purchase and produce at_risk_customers.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_path", type=str, default="./transactions.csv",
                        help="Path to transactions CSV")
    parser.add_argument("--output_path", type=str, default="./at_risk_customers.csv",
                        help="Path to write at-risk customers CSV")
    parser.add_argument("--customer_col", type=str, default="customer_id",
                        help="Customer identifier column name")
    parser.add_argument("--date_col", type=str, default="transaction_date",
                        help="Transaction date column name")
    parser.add_argument("--amount_col", type=str, default="amount",
                        help="Transaction amount column name")
    parser.add_argument("--lapse_threshold_days", type=int, default=60,
                        help="Threshold in days beyond which a customer is considered lapsing")
    parser.add_argument("--risk_ratio_threshold", type=float, default=1.0,
                        help="days_since_last / predicted_days threshold to tag at-risk")
    parser.add_argument("--random_state", type=int, default=42,
                        help="Random seed for model training")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Fraction of training rows used as validation set")
    return parser.parse_args()


def load_transactions(input_path: str, customer_col: str, date_col: str, amount_col: str) -> pd.DataFrame:
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input file not found at {input_path}. Provide --input_path to a CSV with columns: "
            f"{customer_col}, {date_col}, {amount_col}")

    df = pd.read_csv(input_path)
    missing = [c for c in [customer_col, date_col, amount_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {input_path}: {missing}")

    # Standardize dtypes
    df = df.copy()
    df[customer_col] = df[customer_col].astype(str)
    df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Drop rows with invalid data
    before = len(df)
    df = df.dropna(subset=[customer_col, date_col, amount_col])
    after = len(df)
    if after == 0:
        raise ValueError("All rows invalid after cleaning. Check date and amount formats.")
    if after < before:
        warnings.warn(f"Dropped {before - after} invalid rows (bad dates/amounts).")

    # Sort for consistent feature engineering
    df = df.sort_values([customer_col, date_col]).reset_index(drop=True)
    return df


def compute_training_dataset(df: pd.DataFrame, customer_col: str, date_col: str, amount_col: str) -> pd.DataFrame:
    """
    For each transaction except the last per customer, compute the label as days until next purchase.
    Create features available at the time of the current transaction.
    """
    df = df.copy()

    # Within each customer, compute previous and next transaction dates
    df["prev_txn_date"] = df.groupby(customer_col)[date_col].shift(1)
    df["next_txn_date"] = df.groupby(customer_col)[date_col].shift(-1)

    # Gaps
    df["days_since_prev"] = (df[date_col] - df["prev_txn_date"]).dt.days
    df["days_until_next"] = (df["next_txn_date"] - df[date_col]).dt.days

    # Tenure and order index
    df["customer_first_date"] = df.groupby(customer_col)[date_col].transform("min")
    df["tenure_days"] = (df[date_col] - df["customer_first_date"]).dt.days
    df["order_index"] = df.groupby(customer_col).cumcount() + 1
    df["orders_to_date"] = df["order_index"]

    # Rolling purchase frequency counts in trailing windows (30/60/90 days)
    def _rolling_counts(group: pd.DataFrame, window_days: int) -> pd.Series:
        dates = group[date_col].values
        counts = np.zeros(len(group), dtype=int)
        left = 0
        for right in range(len(group)):
            while dates[right] - dates[left] > np.timedelta64(window_days, "D"):
                left += 1
            # include current event in count
            counts[right] = right - left + 1
        return pd.Series(counts, index=group.index)

    df["freq_30d"] = df.groupby(customer_col, group_keys=False).apply(lambda g: _rolling_counts(g, 30))
    df["freq_60d"] = df.groupby(customer_col, group_keys=False).apply(lambda g: _rolling_counts(g, 60))
    df["freq_90d"] = df.groupby(customer_col, group_keys=False).apply(lambda g: _rolling_counts(g, 90))

    # Monetary aggregates
    df["total_spent_to_date"] = df.groupby(customer_col)[amount_col].cumsum()
    df["avg_amount_to_date"] = df.groupby(customer_col)[amount_col].expanding().mean().reset_index(level=0, drop=True)
    df["median_amount_to_date"] = df.groupby(customer_col)[amount_col].expanding().median().reset_index(level=0, drop=True)

    # Interpurchase gap stats up to current point
    df["gap_days"] = df["days_since_prev"]
    def _expanding_stat(group: pd.Series, func: str) -> pd.Series:
        # shift to exclude current row (label time) when appropriate
        shifted = group.shift(0)
        res = getattr(shifted.expanding(), func)()
        return res

    gap_group = df.groupby(customer_col)["gap_days"]
    df["avg_gap_days_to_date"] = _expanding_stat(gap_group, "mean")
    df["median_gap_days_to_date"] = _expanding_stat(gap_group, "median")
    df["std_gap_days_to_date"] = _expanding_stat(gap_group, "std")

    # Label: only rows that have a next transaction
    train_df = df[df["days_until_next"].notna()].copy()
    train_df["days_until_next"] = train_df["days_until_next"].astype(int)

    # Replace inf/nan in feature columns
    feature_cols = [
        "days_since_prev",
        "tenure_days",
        "orders_to_date",
        "freq_30d",
        "freq_60d",
        "freq_90d",
        "total_spent_to_date",
        "avg_amount_to_date",
        "median_amount_to_date",
        "avg_gap_days_to_date",
        "median_gap_days_to_date",
        "std_gap_days_to_date",
        amount_col,
    ]
    train_df[feature_cols] = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return train_df, feature_cols


def create_regression_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Create (X, y) for regression from a raw, clean transaction log.

    Assumptions about input columns (case-sensitive):
      - CustomerID: customer identifier (will be cast to string)
      - InvoiceDate: purchase timestamp (parseable to datetime)
      - Amount: numeric order value for that transaction

    For each customer, we sort by InvoiceDate and construct:
      - y (target): days_between_purchases = days between consecutive orders
                    (defined for all but the last order per customer)
      - X (features) at time of the current order i used to predict the gap to order i+1:
          * avg_order_value_so_far: cumulative mean of Amount up to and including order i
          * total_purchases_so_far: cumulative count up to and including order i
          * day_of_week: day of week (0=Mon..6=Sun) of order i
          * month: month number (1..12) of order i

    Returns
    -------
    X : pd.DataFrame with columns [avg_order_value_so_far, total_purchases_so_far, day_of_week, month]
    y : pd.Series of integers (days_between_purchases)
    """
    required_cols = ["CustomerID", "InvoiceDate", "Amount"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected {required_cols}.")

    work = df[["CustomerID", "InvoiceDate", "Amount"]].copy()
    work["CustomerID"] = work["CustomerID"].astype(str)
    work["Amount"] = pd.to_numeric(work["Amount"], errors="coerce")
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work = work.dropna(subset=["CustomerID", "InvoiceDate", "Amount"]).sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)

    # Per-customer cumulative features
    work["total_purchases_so_far"] = work.groupby("CustomerID").cumcount() + 1
    work["cum_amount_sum"] = work.groupby("CustomerID")["Amount"].cumsum()
    work["avg_order_value_so_far"] = work["cum_amount_sum"] / work["total_purchases_so_far"]
    work["day_of_week"] = work["InvoiceDate"].dt.dayofweek
    work["month"] = work["InvoiceDate"].dt.month

    # Target: days until next purchase, per-customer
    next_date = work.groupby("CustomerID")["InvoiceDate"].shift(-1)
    work["days_between_purchases"] = (next_date - work["InvoiceDate"]).dt.days

    # Keep rows where the next purchase exists (drop the last order per customer)
    model_rows = work[work["days_between_purchases"].notna()].copy()
    model_rows["days_between_purchases"] = model_rows["days_between_purchases"].astype(int)

    X = model_rows[[
        "avg_order_value_so_far",
        "total_purchases_so_far",
        "day_of_week",
        "month",
    ]].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    y = model_rows["days_between_purchases"]
    return X, y


def fit_model(train_df: pd.DataFrame, feature_cols: list, random_state: int, test_size: float):
    X = train_df[feature_cols]
    y = train_df["days_until_next"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if _HAS_LGBM:
        model = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=0.0,
            random_state=random_state,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, y_pred)
    print(f"Validation MAE (days): {mae:.3f}")
    return model


def train_model(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """
    Train a regression model from prepared feature matrix X and target y.

    Prefers LGBMRegressor; falls back to RandomForestRegressor if LightGBM is unavailable.
    Returns the trained model.
    """
    if _HAS_LGBM:
        model = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=0.0,
            random_state=random_state,
        )
    else:
        warnings.warn("LightGBM not available; using RandomForestRegressor.")
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )

    model.fit(X, y)
    return model


def generate_report(df: pd.DataFrame, model, output_path: str = "./at_risk_customers.csv") -> pd.DataFrame:
    """
    Generate and save an at-risk customer report using a trained model.

    Expects columns: CustomerID, InvoiceDate, Amount.
    Steps per customer (latest snapshot):
      - Build features: avg_order_value_so_far, total_purchases_so_far, day_of_week, month
      - Predict predicted_days_until_next_purchase
      - Compute days_since_last_purchase
      - Filter where days_since_last_purchase > predicted_days_until_next_purchase
      - Save to output_path
    """
    required_cols = ["CustomerID", "InvoiceDate", "Amount"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected {required_cols}.")

    work = df[["CustomerID", "InvoiceDate", "Amount"]].copy()
    work["CustomerID"] = work["CustomerID"].astype(str)
    work["Amount"] = pd.to_numeric(work["Amount"], errors="coerce")
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work = work.dropna(subset=["CustomerID", "InvoiceDate", "Amount"]).sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)

    work["total_purchases_so_far"] = work.groupby("CustomerID").cumcount() + 1
    work["cum_amount_sum"] = work.groupby("CustomerID")["Amount"].cumsum()
    work["avg_order_value_so_far"] = work["cum_amount_sum"] / work["total_purchases_so_far"]
    work["day_of_week"] = work["InvoiceDate"].dt.dayofweek
    work["month"] = work["InvoiceDate"].dt.month

    last_idx = work.groupby("CustomerID")["InvoiceDate"].idxmax()
    latest = work.loc[last_idx].copy()

    X_latest = latest[[
        "avg_order_value_so_far",
        "total_purchases_so_far",
        "day_of_week",
        "month",
    ]].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    preds = model.predict(X_latest)
    latest["predicted_days_until_next_purchase"] = np.maximum(preds, 0.0)

    today = pd.Timestamp(datetime.utcnow().date())
    latest["days_since_last_purchase"] = (today - latest["InvoiceDate"]).dt.days

    at_risk = latest[latest["days_since_last_purchase"] > latest["predicted_days_until_next_purchase"]].copy()
    at_risk = at_risk[[
        "CustomerID",
        "InvoiceDate",
        "days_since_last_purchase",
        "predicted_days_until_next_purchase",
        "avg_order_value_so_far",
        "total_purchases_so_far",
    ]].rename(columns={"InvoiceDate": "last_purchase_date"}).sort_values(
        ["days_since_last_purchase"], ascending=False
    )

    out_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    at_risk.to_csv(output_path, index=False)
    return at_risk

def compute_latest_snapshots(df: pd.DataFrame, customer_col: str, date_col: str, amount_col: str) -> pd.DataFrame:
    """Compute latest features per customer from their most recent transaction."""
    df = df.copy()

    df["prev_txn_date"] = df.groupby(customer_col)[date_col].shift(1)
    df["days_since_prev"] = (df[date_col] - df["prev_txn_date"]).dt.days

    df["customer_first_date"] = df.groupby(customer_col)[date_col].transform("min")
    df["tenure_days"] = (df[date_col] - df["customer_first_date"]).dt.days
    df["order_index"] = df.groupby(customer_col).cumcount() + 1
    df["orders_to_date"] = df["order_index"]

    def _rolling_counts(group: pd.DataFrame, window_days: int) -> pd.Series:
        dates = group[date_col].values
        counts = np.zeros(len(group), dtype=int)
        left = 0
        for right in range(len(group)):
            while dates[right] - dates[left] > np.timedelta64(window_days, "D"):
                left += 1
            counts[right] = right - left + 1
        return pd.Series(counts, index=group.index)

    df["freq_30d"] = df.groupby(customer_col, group_keys=False).apply(lambda g: _rolling_counts(g, 30))
    df["freq_60d"] = df.groupby(customer_col, group_keys=False).apply(lambda g: _rolling_counts(g, 60))
    df["freq_90d"] = df.groupby(customer_col, group_keys=False).apply(lambda g: _rolling_counts(g, 90))

    df["total_spent_to_date"] = df.groupby(customer_col)[amount_col].cumsum()
    df["avg_amount_to_date"] = df.groupby(customer_col)[amount_col].expanding().mean().reset_index(level=0, drop=True)
    df["median_amount_to_date"] = df.groupby(customer_col)[amount_col].expanding().median().reset_index(level=0, drop=True)

    df["gap_days"] = df["days_since_prev"]
    gap_group = df.groupby(customer_col)["gap_days"]
    df["avg_gap_days_to_date"] = gap_group.expanding().mean().reset_index(level=0, drop=True)
    df["median_gap_days_to_date"] = gap_group.expanding().median().reset_index(level=0, drop=True)
    df["std_gap_days_to_date"] = gap_group.expanding().std().reset_index(level=0, drop=True)

    # Take latest row per customer
    idx = df.groupby(customer_col)[date_col].idxmax()
    latest = df.loc[idx].copy()

    latest[[
        "days_since_prev",
        "tenure_days",
        "orders_to_date",
        "freq_30d",
        "freq_60d",
        "freq_90d",
        "total_spent_to_date",
        "avg_amount_to_date",
        "median_amount_to_date",
        "avg_gap_days_to_date",
        "median_gap_days_to_date",
        "std_gap_days_to_date",
        amount_col,
    ]] = latest[[
        "days_since_prev",
        "tenure_days",
        "orders_to_date",
        "freq_30d",
        "freq_60d",
        "freq_90d",
        "total_spent_to_date",
        "avg_amount_to_date",
        "median_amount_to_date",
        "avg_gap_days_to_date",
        "median_gap_days_to_date",
        "std_gap_days_to_date",
        amount_col,
    ]].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return latest


def compute_risk_report(
    latest: pd.DataFrame,
    feature_cols: list,
    customer_col: str,
    date_col: str,
    amount_col: str,
    model,
    lapse_threshold_days: int,
    risk_ratio_threshold: float,
) -> pd.DataFrame:
    X_latest = latest[feature_cols]
    preds = model.predict(X_latest)
    preds = np.maximum(preds, 0.0)  # no negative days

    latest = latest.copy()
    latest["predicted_days_until_next"] = preds
    latest["last_purchase_date"] = latest[date_col]

    # Risk metrics
    today = pd.Timestamp(datetime.utcnow().date())
    latest["days_since_last_purchase"] = (today - latest["last_purchase_date"]).dt.days
    latest["predicted_next_purchase_date"] = latest["last_purchase_date"] + pd.to_timedelta(latest["predicted_days_until_next"].round().astype(int), unit="D")
    latest["days_overdue_vs_pred"] = latest["days_since_last_purchase"] - latest["predicted_days_until_next"]
    latest["risk_score"] = latest["days_since_last_purchase"] / latest["predicted_days_until_next"].replace(0, np.nan)
    latest["risk_score"] = latest["risk_score"].fillna(np.inf)

    # At-risk rules
    at_risk_mask = (
        (latest["days_since_last_purchase"] >= lapse_threshold_days) |
        (latest["risk_score"] >= risk_ratio_threshold)
    )
    latest["at_risk"] = at_risk_mask

    # Select output columns
    out_cols = [
        customer_col,
        "last_purchase_date",
        "days_since_last_purchase",
        "predicted_days_until_next",
        "predicted_next_purchase_date",
        "risk_score",
        "days_overdue_vs_pred",
        "orders_to_date",
        "total_spent_to_date",
        "avg_gap_days_to_date",
        "freq_90d",
        "at_risk",
    ]
    report = latest[out_cols].sort_values(["at_risk", "risk_score", "days_overdue_vs_pred"], ascending=[False, False, False])
    return report


def main():
    args = parse_args()

    # New simplified flow using CustomerID/InvoiceDate/Amount
    if not os.path.exists(args.input_path):
        print(f"Input file not found at {args.input_path}")
        sys.exit(1)

    raw = pd.read_csv(args.input_path)
    try:
        X, y = create_regression_features(raw)
    except Exception as e:
        print(f"Failed to build regression features: {e}")
        sys.exit(1)

    if len(X) == 0:
        print("Not enough data to train (no consecutive purchases per customer). Exiting.")
        sys.exit(1)

    print(f"Training rows: {len(X)} | Features: {X.shape[1]}")
    model = train_model(X, y, random_state=args.random_state)

    at_risk = generate_report(raw, model, output_path=args.output_path)
    print(f"Wrote at-risk report to {args.output_path} | rows={len(at_risk)}")


if __name__ == "__main__":
    main()


