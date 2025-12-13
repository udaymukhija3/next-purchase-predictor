"""
Business metrics calculator for ROI analysis and executive reporting.

This module provides tools to translate ML model predictions into business KPIs:
- Revenue impact of interventions
- Cost-benefit analysis of retention campaigns
- Customer segment profitability
- Campaign ROI projections
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np


@dataclass
class CampaignROI:
    """
    ROI calculation for customer intervention campaigns.

    Attributes
    ----------
    campaign_name : str
        Name of the intervention campaign
    customers_targeted : int
        Number of customers in campaign
    campaign_cost : float
        Total cost of campaign ($)
    expected_revenue : float
        Expected revenue from retained customers ($)
    roi_percentage : float
        Return on investment (%)
    net_profit : float
        Expected profit after costs ($)
    success_rate : float
        Predicted campaign success rate (0-1)
    """
    campaign_name: str
    customers_targeted: int
    campaign_cost: float
    expected_revenue: float
    roi_percentage: float
    net_profit: float
    success_rate: float


@dataclass
class SegmentAnalysis:
    """
    Performance analysis for customer segments.

    Attributes
    ----------
    segment_name : str
        Customer segment identifier
    customer_count : int
        Number of customers in segment
    avg_clv : float
        Average customer lifetime value ($)
    churn_rate : float
        Predicted churn rate (%)
    total_risk : float
        Total revenue at risk ($)
    recommended_budget : float
        Suggested marketing budget for segment ($)
    """
    segment_name: str
    customer_count: int
    avg_clv: float
    churn_rate: float
    total_risk: float
    recommended_budget: float


class BusinessMetricsCalculator:
    """
    Calculate business impact metrics from ML predictions.

    This class bridges the gap between ML model outputs and executive KPIs,
    enabling data-driven business decisions.

    Example
    -------
    >>> calculator = BusinessMetricsCalculator(
    ...     avg_campaign_cost_per_customer=5.0,
    ...     retention_success_rate=0.3,
    ...     discount_rate_annual=0.1
    ... )
    >>> roi = calculator.calculate_campaign_roi(predictions)
    >>> print(f"Expected ROI: {roi.roi_percentage:.1f}%")
    """

    def __init__(
        self,
        avg_campaign_cost_per_customer: float = 5.0,
        retention_success_rate: float = 0.25,
        discount_rate_annual: float = 0.10,
        churn_revenue_loss_rate: float = 1.0,
    ):
        """
        Initialize business metrics calculator.

        Parameters
        ----------
        avg_campaign_cost_per_customer : float, default=5.0
            Average cost to run retention campaign per customer ($)
        retention_success_rate : float, default=0.25
            Probability campaign successfully retains at-risk customer
        discount_rate_annual : float, default=0.10
            Annual discount rate for NPV calculations
        churn_revenue_loss_rate : float, default=1.0
            Fraction of CLV lost when customer churns (1.0 = total loss)
        """
        self.avg_campaign_cost_per_customer = avg_campaign_cost_per_customer
        self.retention_success_rate = retention_success_rate
        self.discount_rate_annual = discount_rate_annual
        self.churn_revenue_loss_rate = churn_revenue_loss_rate

    def calculate_campaign_roi(
        self,
        predictions: List[Any],  # List[PredictionOutput]
        campaign_name: str = "At-Risk Retention Campaign",
        risk_threshold: float = 50.0,
    ) -> CampaignROI:
        """
        Calculate ROI for a targeted intervention campaign.

        Parameters
        ----------
        predictions : List[PredictionOutput]
            Model predictions for all customers
        campaign_name : str
            Name of the campaign
        risk_threshold : float
            Minimum risk score to target (0-100)

        Returns
        -------
        CampaignROI
            Detailed ROI analysis
        """
        # Filter to at-risk customers
        at_risk_customers = [
            p for p in predictions if p.risk_score >= risk_threshold
        ]

        if not at_risk_customers:
            return CampaignROI(
                campaign_name=campaign_name,
                customers_targeted=0,
                campaign_cost=0.0,
                expected_revenue=0.0,
                roi_percentage=0.0,
                net_profit=0.0,
                success_rate=0.0,
            )

        # Campaign costs
        n_customers = len(at_risk_customers)
        total_cost = n_customers * self.avg_campaign_cost_per_customer

        # Expected revenue: sum of CLV * churn_prob * success_rate
        expected_revenue = sum(
            p.customer_lifetime_value * p.churn_probability * self.retention_success_rate
            for p in at_risk_customers
        )

        # ROI calculation
        net_profit = expected_revenue - total_cost
        roi_percentage = (net_profit / total_cost * 100) if total_cost > 0 else 0.0

        # Average success probability (weighted by churn probability)
        total_churn_prob = sum(p.churn_probability for p in at_risk_customers)
        avg_success_rate = (
            self.retention_success_rate * total_churn_prob / n_customers
            if n_customers > 0 else 0.0
        )

        return CampaignROI(
            campaign_name=campaign_name,
            customers_targeted=n_customers,
            campaign_cost=total_cost,
            expected_revenue=expected_revenue,
            roi_percentage=roi_percentage,
            net_profit=net_profit,
            success_rate=avg_success_rate,
        )

    def analyze_segments(
        self,
        predictions: List[Any],  # List[PredictionOutput]
    ) -> List[SegmentAnalysis]:
        """
        Analyze customer segments for targeted marketing strategy.

        Parameters
        ----------
        predictions : List[PredictionOutput]
            Model predictions for all customers

        Returns
        -------
        List[SegmentAnalysis]
            Analysis for each customer segment
        """
        # Group by segment
        segments = {}
        for pred in predictions:
            if pred.segment not in segments:
                segments[pred.segment] = []
            segments[pred.segment].append(pred)

        # Analyze each segment
        analyses = []
        for segment_name, segment_preds in segments.items():
            customer_count = len(segment_preds)
            avg_clv = np.mean([p.customer_lifetime_value for p in segment_preds])
            avg_churn_prob = np.mean([p.churn_probability for p in segment_preds])
            churn_rate = avg_churn_prob * 100

            # Revenue at risk
            total_risk = sum(
                p.customer_lifetime_value * p.churn_probability
                for p in segment_preds
            )

            # Recommended budget: cost to target all at-risk (churn_prob > 0.5)
            at_risk_count = sum(1 for p in segment_preds if p.churn_probability > 0.5)
            recommended_budget = at_risk_count * self.avg_campaign_cost_per_customer

            analyses.append(SegmentAnalysis(
                segment_name=segment_name,
                customer_count=customer_count,
                avg_clv=avg_clv,
                churn_rate=churn_rate,
                total_risk=total_risk,
                recommended_budget=recommended_budget,
            ))

        # Sort by total risk (descending)
        analyses.sort(key=lambda x: x.total_risk, reverse=True)
        return analyses

    def generate_executive_summary(
        self,
        predictions: List[Any],  # List[PredictionOutput]
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate executive summary report with business metrics.

        Parameters
        ----------
        predictions : List[PredictionOutput]
            Model predictions for all customers
        output_path : str, optional
            Path to save report markdown file

        Returns
        -------
        str
            Formatted executive summary
        """
        # Overall metrics
        total_customers = len(predictions)
        total_clv = sum(p.customer_lifetime_value for p in predictions)
        avg_clv = total_clv / total_customers if total_customers > 0 else 0

        at_risk_customers = [p for p in predictions if p.risk_score >= 50]
        at_risk_pct = len(at_risk_customers) / total_customers * 100 if total_customers > 0 else 0

        total_risk = sum(
            p.customer_lifetime_value * p.churn_probability for p in predictions
        )

        # Calculate ROI for standard campaign
        roi = self.calculate_campaign_roi(predictions)

        # Segment analysis
        segments = self.analyze_segments(predictions)

        # Build report
        report_lines = [
            "# Executive Summary: Customer Value Optimization",
            "",
            "## Key Business Metrics",
            "",
            f"**Total Customer Base:** {total_customers:,}",
            f"**Total Customer Lifetime Value:** ${total_clv:,.2f}",
            f"**Average CLV per Customer:** ${avg_clv:,.2f}",
            "",
            f"**At-Risk Customers:** {len(at_risk_customers):,} ({at_risk_pct:.1f}%)",
            f"**Revenue at Risk:** ${total_risk:,.2f}",
            "",
            "---",
            "",
            "## Recommended Intervention Campaign",
            "",
            f"**Campaign:** {roi.campaign_name}",
            f"**Target:** {roi.customers_targeted:,} high-risk customers",
            f"**Investment Required:** ${roi.campaign_cost:,.2f}",
            "",
            f"### Expected Returns",
            f"- **Expected Revenue Recovery:** ${roi.expected_revenue:,.2f}",
            f"- **Net Profit:** ${roi.net_profit:,.2f}",
            f"- **ROI:** {roi.roi_percentage:.1f}%",
            f"- **Estimated Success Rate:** {roi.success_rate*100:.1f}%",
            "",
        ]

        # ROI interpretation
        if roi.roi_percentage > 100:
            report_lines.append(
                f"✅ **Recommendation:** PROCEED - Campaign expected to generate "
                f"${roi.net_profit:,.2f} in net profit."
            )
        elif roi.roi_percentage > 0:
            report_lines.append(
                f"⚠️ **Recommendation:** CONSIDER - Positive ROI but moderate returns. "
                f"Optimize campaign targeting or reduce costs."
            )
        else:
            report_lines.append(
                f"❌ **Recommendation:** REVISE - Negative ROI. Campaign costs exceed "
                f"expected returns. Improve targeting or reduce campaign spend."
            )

        report_lines.extend([
            "",
            "---",
            "",
            "## Customer Segment Analysis",
            "",
            "| Segment | Customers | Avg CLV | Churn Rate | Revenue at Risk | Recommended Budget |",
            "|---------|-----------|---------|------------|-----------------|-------------------|",
        ])

        for seg in segments:
            report_lines.append(
                f"| {seg.segment_name} | {seg.customer_count:,} | "
                f"${seg.avg_clv:,.2f} | {seg.churn_rate:.1f}% | "
                f"${seg.total_risk:,.2f} | ${seg.recommended_budget:,.2f} |"
            )

        report_lines.extend([
            "",
            "---",
            "",
            "## Action Items",
            "",
        ])

        # Priority actions based on segment analysis
        if segments:
            top_risk_segment = segments[0]
            report_lines.extend([
                f"1. **Immediate Focus:** Target '{top_risk_segment.segment_name}' segment",
                f"   - {top_risk_segment.customer_count:,} customers",
                f"   - ${top_risk_segment.total_risk:,.2f} revenue at risk",
                f"   - Allocate ${top_risk_segment.recommended_budget:,.2f} budget",
                "",
                "2. **Campaign Execution:**",
                "   - Deploy personalized retention offers",
                "   - Monitor response rates weekly",
                "   - A/B test messaging and incentives",
                "",
                "3. **Performance Tracking:**",
                "   - Track campaign ROI monthly",
                "   - Measure churn rate changes by segment",
                "   - Adjust targeting based on results",
            ])

        report_lines.extend([
            "",
            "---",
            "",
            f"*Report generated based on {total_customers:,} customer predictions*",
            f"*Campaign assumptions: ${self.avg_campaign_cost_per_customer}/customer, "
            f"{self.retention_success_rate*100:.0f}% success rate*",
        ])

        report = "\n".join(report_lines)

        if output_path:
            with open(output_path, "w") as f:
                f.write(report)

        return report
