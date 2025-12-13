"""
Intervention impact simulator for what-if analysis.

This module enables business stakeholders to simulate the impact of
different intervention strategies before deployment.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np


class InterventionSimulator:
    """
    Simulate the business impact of different customer intervention strategies.

    Use this tool to answer questions like:
    - "What if we target only customers with >70% churn probability?"
    - "What's the optimal discount percentage to maximize ROI?"
    - "Should we focus on high-value or high-risk customers?"

    Example
    -------
    >>> simulator = InterventionSimulator()
    >>> scenarios = simulator.simulate_targeting_strategies(predictions)
    >>> best = max(scenarios, key=lambda x: x['roi'])
    >>> print(f"Best strategy: {best['strategy']} with {best['roi']:.1f}% ROI")
    """

    def __init__(
        self,
        base_retention_rate: float = 0.25,
        cost_per_customer: float = 5.0,
    ):
        """
        Initialize intervention simulator.

        Parameters
        ----------
        base_retention_rate : float
            Baseline probability of retaining at-risk customer
        cost_per_customer : float
            Cost of intervention per customer ($)
        """
        self.base_retention_rate = base_retention_rate
        self.cost_per_customer = cost_per_customer

    def simulate_targeting_strategies(
        self,
        predictions: List[Any],  # List[PredictionOutput]
    ) -> List[Dict[str, Any]]:
        """
        Simulate multiple targeting strategies and compare ROI.

        Parameters
        ----------
        predictions : List[PredictionOutput]
            Customer predictions

        Returns
        -------
        List[Dict]
            Results for each strategy with metrics
        """
        strategies = [
            {
                "name": "All At-Risk (Risk > 50)",
                "filter": lambda p: p.risk_score > 50,
            },
            {
                "name": "High Risk Only (Risk > 70)",
                "filter": lambda p: p.risk_score > 70,
            },
            {
                "name": "High Churn Probability (>60%)",
                "filter": lambda p: p.churn_probability > 0.6,
            },
            {
                "name": "High Value At-Risk (CLV > $500, Risk > 50)",
                "filter": lambda p: p.customer_lifetime_value > 500 and p.risk_score > 50,
            },
            {
                "name": "VIP Segment Only",
                "filter": lambda p: p.segment == "VIP" and p.risk_score > 40,
            },
        ]

        results = []
        for strategy in strategies:
            targeted = [p for p in predictions if strategy["filter"](p)]

            if not targeted:
                results.append({
                    "strategy": strategy["name"],
                    "customers_targeted": 0,
                    "cost": 0,
                    "expected_revenue": 0,
                    "roi": 0,
                    "avg_clv": 0,
                })
                continue

            cost = len(targeted) * self.cost_per_customer
            expected_revenue = sum(
                p.customer_lifetime_value * p.churn_probability * self.base_retention_rate
                for p in targeted
            )
            roi = (expected_revenue - cost) / cost * 100 if cost > 0 else 0
            avg_clv = sum(p.customer_lifetime_value for p in targeted) / len(targeted)

            results.append({
                "strategy": strategy["name"],
                "customers_targeted": len(targeted),
                "cost": cost,
                "expected_revenue": expected_revenue,
                "roi": roi,
                "avg_clv": avg_clv,
            })

        return results

    def simulate_discount_levels(
        self,
        predictions: List[Any],
        risk_threshold: float = 50.0,
    ) -> pd.DataFrame:
        """
        Simulate impact of different discount percentages on ROI.

        Parameters
        ----------
        predictions : List[PredictionOutput]
            Customer predictions
        risk_threshold : float
            Minimum risk score to target

        Returns
        -------
        pd.DataFrame
            Discount level simulation results
        """
        at_risk = [p for p in predictions if p.risk_score >= risk_threshold]

        discount_levels = [5, 10, 15, 20, 25, 30]
        results = []

        for discount_pct in discount_levels:
            # Cost increases with discount
            cost_per_customer = self.cost_per_customer + (discount_pct * 0.5)
            total_cost = len(at_risk) * cost_per_customer

            # Retention rate improves with discount (diminishing returns)
            retention_boost = 1 + (discount_pct / 100) * 1.5
            adjusted_retention = min(self.base_retention_rate * retention_boost, 0.7)

            # Expected revenue
            expected_revenue = sum(
                p.customer_lifetime_value * p.churn_probability * adjusted_retention
                for p in at_risk
            )

            roi = (expected_revenue - total_cost) / total_cost * 100 if total_cost > 0 else 0

            results.append({
                "discount_pct": discount_pct,
                "cost_per_customer": cost_per_customer,
                "total_cost": total_cost,
                "retention_rate": adjusted_retention,
                "expected_revenue": expected_revenue,
                "roi": roi,
            })

        return pd.DataFrame(results)
