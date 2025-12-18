#!/usr/bin/env python3
"""
BUSINESS IMPACT DEMONSTRATION
==============================

This script demonstrates the full business value of the Customer Lifetime Value
Optimization System. Use this to show recruiters/stakeholders:

1. Baseline comparison (proving ML adds value)
2. Multi-objective predictions (next purchase + value + churn)
3. Business ROI calculations (dollar impact)
4. Customer segmentation strategy
5. Production monitoring capabilities

Run this to generate a complete business case presentation.

Usage:
    python demo_business_impact.py
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from next_purchase_predictor.features.engineering import FeatureEngineer
from next_purchase_predictor.models.multi_objective import MultiObjectivePredictor
from next_purchase_predictor.baselines.benchmark import BaselineComparator
from next_purchase_predictor.baselines.naive_baselines import (
    LastGapBaseline,
    MedianGapBaseline,
    GlobalMedianBaseline,
)
from next_purchase_predictor.business.metrics import BusinessMetricsCalculator
from next_purchase_predictor.business.impact_simulator import InterventionSimulator
from next_purchase_predictor.monitoring.production_monitor import ProductionMonitor

# For loading data
from run_lapsing_customer_report import load_transactions, create_regression_features


def print_section(title: str):
    """Pretty print section headers."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def main():
    print_section("CUSTOMER LIFETIME VALUE OPTIMIZATION SYSTEM - BUSINESS IMPACT DEMO")

    # Load data
    print("📊 Loading transaction data...")
    input_path = "./transactions.csv"

    if not Path(input_path).exists():
        print(f"❌ Error: {input_path} not found")
        print("   Run: python scripts/generate_sample_data.py first")
        return

    df = load_transactions(input_path, "CustomerID", "InvoiceDate", "Amount")
    print(f"   ✓ Loaded {len(df):,} transactions from {df['CustomerID'].nunique():,} customers")

    # Feature engineering
    print("\n🔧 Engineering features...")
    engineer = FeatureEngineer()

    # Build training features using the comprehensive set
    X, y, feature_names = engineer.build_training_features(df, simple=False)
    print(f"   ✓ Created {len(X):,} training samples with {len(feature_names)} features")

    # Train/test split (time-based)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"   ✓ Training set: {len(X_train):,} samples")
    print(f"   ✓ Test set: {len(X_test):,} samples")

    # =============================================================================
    # SECTION 1: BASELINE COMPARISON
    # =============================================================================
    print_section("1. BASELINE COMPARISON: Proving ML Adds Value")

    print("Training baseline models and ML model...")
    comparator = BaselineComparator()

    # Add baselines
    comparator.add_baseline("Naive: Last Gap", LastGapBaseline())
    comparator.add_baseline("Naive: Median Gap", MedianGapBaseline())
    comparator.add_baseline("Naive: Global Median", GlobalMedianBaseline())

    # Add ML model
    from sklearn.ensemble import RandomForestRegressor
    ml_model = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
    comparator.add_baseline("ML: Random Forest", ml_model)

    try:
        from lightgbm import LGBMRegressor
        lgbm_model = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        comparator.add_baseline("ML: LightGBM (Production Model)", lgbm_model)
    except ImportError:
        print("   ⚠ LightGBM not available, using Random Forest only")

    # Evaluate
    results = comparator.evaluate(X_train, y_train, X_test, y_test)
    print("\n📊 Performance Comparison:\n")
    print(results[["Model", "MAE (days)", "RMSE (days)", "R² Score", "Improvement vs Worst (%)"]].to_string(index=False))

    # Save baseline report
    baseline_report = comparator.generate_report("./reports/baseline_comparison.md")
    print("\n   ✓ Detailed baseline comparison saved to: ./reports/baseline_comparison.md")

    # =============================================================================
    # SECTION 2: MULTI-OBJECTIVE PREDICTION SYSTEM
    # =============================================================================
    print_section("2. MULTI-OBJECTIVE PREDICTION: Beyond Simple Churn")

    print("Training multi-objective predictor...")
    print("   - Next purchase timing (days)")
    print("   - Next purchase value ($)")
    print("   - Churn probability (0-1)")

    # Create synthetic purchase values for demo (normally from historical data)
    y_value_train = X_train["avg_amount_to_date"] * (1 + np.random.normal(0, 0.2, len(X_train)))
    y_value_train = np.maximum(y_value_train, 1.0)

    # Train multi-objective model
    multi_predictor = MultiObjectivePredictor()
    multi_predictor.fit(X_train, y_train, y_value=y_value_train)
    print("   ✓ Multi-objective model trained")

    # Generate predictions on latest customer snapshots
    print("\n🔮 Generating predictions for all customers...")
    latest_features = engineer.build_prediction_features(df)
    customer_ids = latest_features.index

    predictions = multi_predictor.predict(
        latest_features[feature_names],
        customer_ids=customer_ids,
    )
    print(f"   ✓ Generated predictions for {len(predictions):,} customers")

    # Show sample predictions
    print("\n📋 Sample Predictions:\n")
    sample_df = pd.DataFrame([p.to_dict() for p in predictions[:10]])
    print(sample_df[["customer_id", "days_until_next_purchase", "next_purchase_value",
                      "churn_probability", "risk_score", "segment"]].to_string(index=False))

    # =============================================================================
    # SECTION 3: BUSINESS ROI ANALYSIS
    # =============================================================================
    print_section("3. BUSINESS IMPACT ANALYSIS: ROI & Revenue at Risk")

    calculator = BusinessMetricsCalculator(
        avg_campaign_cost_per_customer=5.0,
        retention_success_rate=0.30,  # 30% success rate
    )

    # Campaign ROI
    print("💰 Calculating intervention campaign ROI...\n")
    roi = calculator.calculate_campaign_roi(predictions, risk_threshold=50.0)

    print(f"Campaign: {roi.campaign_name}")
    print(f"  Target Customers: {roi.customers_targeted:,}")
    print(f"  Campaign Cost: ${roi.campaign_cost:,.2f}")
    print(f"  Expected Revenue Recovery: ${roi.expected_revenue:,.2f}")
    print(f"  Net Profit: ${roi.net_profit:,.2f}")
    print(f"  ROI: {roi.roi_percentage:.1f}%")
    print(f"  Success Rate: {roi.success_rate*100:.1f}%")

    if roi.roi_percentage > 100:
        print(f"\n  ✅ RECOMMENDATION: PROCEED - Expected to generate ${roi.net_profit:,.2f} in profit")
    else:
        print(f"\n  ⚠️ RECOMMENDATION: OPTIMIZE - Adjust targeting or reduce costs")

    # Segment analysis
    print("\n\n📊 Customer Segment Analysis:\n")
    segments = calculator.analyze_segments(predictions)

    seg_df = pd.DataFrame([
        {
            "Segment": s.segment_name,
            "Customers": s.customer_count,
            "Avg CLV": f"${s.avg_clv:,.2f}",
            "Churn Rate": f"{s.churn_rate:.1f}%",
            "Revenue at Risk": f"${s.total_risk:,.2f}",
            "Recommended Budget": f"${s.recommended_budget:,.2f}",
        }
        for s in segments
    ])
    print(seg_df.to_string(index=False))

    # Generate executive summary
    print("\n📄 Generating executive summary report...")
    exec_summary = calculator.generate_executive_summary(
        predictions,
        output_path="./reports/executive_summary.md"
    )
    print("   ✓ Executive summary saved to: ./reports/executive_summary.md")

    # =============================================================================
    # SECTION 4: INTERVENTION SIMULATION
    # =============================================================================
    print_section("4. WHAT-IF ANALYSIS: Optimizing Intervention Strategy")

    simulator = InterventionSimulator(
        base_retention_rate=0.30,
        cost_per_customer=5.0,
    )

    print("🎯 Simulating targeting strategies...\n")
    strategies = simulator.simulate_targeting_strategies(predictions)

    strat_df = pd.DataFrame(strategies)
    print(strat_df[["strategy", "customers_targeted", "cost", "expected_revenue", "roi"]].to_string(index=False))

    best_strategy = max(strategies, key=lambda x: x["roi"])
    print(f"\n   ✅ Best Strategy: {best_strategy['strategy']}")
    print(f"      ROI: {best_strategy['roi']:.1f}%")
    print(f"      Net Profit: ${best_strategy['expected_revenue'] - best_strategy['cost']:,.2f}")

    # Discount optimization
    print("\n\n💳 Simulating discount level impact...\n")
    discount_results = simulator.simulate_discount_levels(predictions, risk_threshold=50.0)
    print(discount_results[["discount_pct", "retention_rate", "total_cost", "expected_revenue", "roi"]].to_string(index=False))

    optimal_discount = discount_results.loc[discount_results["roi"].idxmax()]
    print(f"\n   ✅ Optimal Discount: {optimal_discount['discount_pct']:.0f}%")
    print(f"      ROI: {optimal_discount['roi']:.1f}%")
    print(f"      Retention Rate: {optimal_discount['retention_rate']*100:.1f}%")

    # =============================================================================
    # SECTION 5: PRODUCTION MONITORING
    # =============================================================================
    print_section("5. PRODUCTION MONITORING: System Health Tracking")

    print("🔍 Setting up production monitoring...")

    monitor = ProductionMonitor(
        reference_data=X_train,
        reference_predictions=multi_predictor.timing_model.predict(X_train),
        feature_columns=feature_names,
        performance_threshold_pct=10.0,
        drift_threshold=0.3,
    )

    # Simulate monitoring a new batch
    print("\n📡 Monitoring test batch...")
    current_preds = multi_predictor.timing_model.predict(X_test)

    monitoring_results = monitor.check_prediction_batch(
        current_data=X_test,
        current_predictions=current_preds,
        current_targets=y_test.values,
        batch_id=f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    print(f"\n   Batch ID: {monitoring_results['batch_id']}")
    print(f"   Timestamp: {monitoring_results['timestamp']}")
    print(f"\n   Monitoring Checks:")

    for check_name, check_result in monitoring_results["checks"].items():
        status_emoji = "✅" if check_result["status"] == "OK" else "⚠️" if check_result["status"] == "ALERT" else "❌"
        print(f"      {status_emoji} {check_name.replace('_', ' ').title()}: {check_result['status']}")
        if "message" in check_result:
            print(f"         {check_result['message']}")

    if monitoring_results["alerts"]:
        print(f"\n   🚨 {len(monitoring_results['alerts'])} alert(s) generated:")
        for alert in monitoring_results["alerts"]:
            print(f"      - [{alert['severity']}] {alert['message']}")

    # Save monitoring report
    monitor.save_monitoring_report(Path("./reports/monitoring_report.json"))
    print("\n   ✓ Monitoring report saved to: ./reports/monitoring_report.json")

    # Dashboard metrics
    dashboard_metrics = monitor.generate_dashboard_metrics()
    print(f"\n   📊 System Health: {dashboard_metrics.get('system_health', 'UNKNOWN')}")

    # =============================================================================
    # SUMMARY
    # =============================================================================
    print_section("DEMO COMPLETE: Business Impact Summary")

    print("✅ Key Deliverables Generated:")
    print("   1. Baseline Comparison Report → ./reports/baseline_comparison.md")
    print("   2. Executive Summary with ROI → ./reports/executive_summary.md")
    print("   3. Monitoring Report → ./reports/monitoring_report.json")

    print("\n📈 Business Value Demonstrated:")
    print(f"   • ML Model Improvement: {results.iloc[0]['Improvement vs Worst (%)']:.1f}% over naive baseline")
    print(f"   • Expected Campaign ROI: {roi.roi_percentage:.1f}%")
    print(f"   • Potential Profit: ${roi.net_profit:,.2f}")
    print(f"   • Customers Protected: {roi.customers_targeted:,}")

    print("\n🎯 What This Demonstrates:")
    print("   ✓ Rigorous baseline comparison (scientific method)")
    print("   ✓ Multi-objective optimization (beyond simple churn)")
    print("   ✓ Business-first thinking (ROI, segments, strategy)")
    print("   ✓ Production monitoring (drift detection, alerts)")
    print("   ✓ Decision support (what-if analysis, simulations)")

    print("\n💼 For Recruiters/Interviewers:")
    print("   This system demonstrates:")
    print("   • End-to-end ML product development")
    print("   • Business value quantification")
    print("   • Production engineering best practices")
    print("   • Cross-functional impact (data → business → product)")

    print("\n" + "=" * 80)
    print("  Next steps: Review reports in ./reports/ directory")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # Create reports directory
    Path("./reports").mkdir(exist_ok=True)

    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
