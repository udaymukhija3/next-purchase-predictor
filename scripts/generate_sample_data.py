#!/usr/bin/env python3
"""Generate sample transaction data for testing and demos."""

import random
from datetime import datetime, timedelta
from pathlib import Path

import click
import numpy as np
import pandas as pd


def generate_sample_transactions(
    n_customers: int = 1000,
    start_date: datetime = None,
    end_date: datetime = None,
    avg_purchases_per_customer: int = 10,
    avg_order_value: float = 50.0,
) -> pd.DataFrame:
    """
    Generate realistic sample transaction data.

    Args:
        n_customers: Number of unique customers
        start_date: Start date for transactions
        end_date: End date for transactions
        avg_purchases_per_customer: Average number of purchases per customer
        avg_order_value: Average transaction amount

    Returns:
        DataFrame with sample transactions
    """
    if start_date is None:
        start_date = datetime.now() - timedelta(days=365)
    if end_date is None:
        end_date = datetime.now()

    transactions = []
    np.random.seed(42)
    random.seed(42)

    for customer_id in range(1, n_customers + 1):
        # Determine customer segment
        segment = random.choice(["high_frequency", "medium_frequency", "low_frequency"])

        if segment == "high_frequency":
            n_purchases = np.random.poisson(avg_purchases_per_customer * 2)
            avg_gap_days = 15
            purchase_variance = 10
        elif segment == "medium_frequency":
            n_purchases = np.random.poisson(avg_purchases_per_customer)
            avg_gap_days = 30
            purchase_variance = 15
        else:  # low_frequency
            n_purchases = np.random.poisson(avg_purchases_per_customer * 0.5)
            avg_gap_days = 60
            purchase_variance = 30

        n_purchases = max(2, n_purchases)  # Ensure at least 2 purchases

        # Generate purchase dates
        current_date = start_date + timedelta(days=random.randint(0, 30))
        for _ in range(n_purchases):
            if current_date > end_date:
                break

            # Generate transaction amount (log-normal distribution)
            amount = np.random.lognormal(
                mean=np.log(avg_order_value), sigma=0.5
            )
            amount = max(1.0, round(amount, 2))

            transactions.append({
                "CustomerID": f"CUST{customer_id:05d}",
                "InvoiceDate": current_date,
                "Amount": amount,
            })

            # Next purchase date
            gap_days = max(
                1,
                int(np.random.normal(avg_gap_days, purchase_variance))
            )
            current_date += timedelta(days=gap_days)

    df = pd.DataFrame(transactions)
    df = df.sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)

    return df


@click.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("transactions.csv"),
    help="Output path for generated CSV",
)
@click.option(
    "--n-customers",
    type=int,
    default=1000,
    help="Number of customers to generate",
)
@click.option(
    "--avg-purchases",
    type=int,
    default=10,
    help="Average purchases per customer",
)
def main(output: Path, n_customers: int, avg_purchases: int) -> None:
    """
    Generate sample transaction data for testing.

    Example:
        python scripts/generate_sample_data.py
        python scripts/generate_sample_data.py --n-customers 5000 --output data/transactions.csv
    """
    click.echo(f"Generating sample data for {n_customers} customers...")

    df = generate_sample_transactions(
        n_customers=n_customers,
        avg_purchases_per_customer=avg_purchases,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    click.echo(f"✓ Generated {len(df)} transactions for {df['CustomerID'].nunique()} customers")
    click.echo(f"✓ Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
    click.echo(f"✓ Saved to: {output}")


if __name__ == "__main__":
    main()
