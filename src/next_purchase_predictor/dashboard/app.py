"""
Streamlit dashboard for Next Purchase Predictor.

This module provides an interactive web interface for:
- Uploading transaction data
- Training models
- Generating predictions
- Visualizing results and model performance
"""

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

# Add src to path for local development
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from next_purchase_predictor import (
    ChurnPredictor,
    FeatureEngineer,
    ModelTrainer,
    ReportGenerator,
    TransactionLoader,
)
from next_purchase_predictor.config import AppConfig, ModelConfig


def load_config() -> AppConfig:
    """Load configuration from config.yaml if it exists, else use defaults."""
    config_path = Path("config.yaml")
    if config_path.exists():
        return AppConfig.from_yaml(config_path)
    else:
        # Return default config
        return AppConfig(
            data={"input_path": "transactions.csv"},
            model=ModelConfig(),
            training={"backtest_folds": 3, "test_size": 0.2},
            output={"model_dir": "./models", "report_path": "./reports"},
        )


def setup_page() -> None:
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Next Purchase Predictor",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🛒 Next Purchase Predictor")
    st.markdown(
        """
        **Predict when customers will make their next purchase and identify at-risk customers.**

        Upload your transaction data, train a model, and generate actionable insights.
        """
    )


def load_data_section() -> Optional[pd.DataFrame]:
    """Data loading section with file upload or sample data."""
    st.header("📊 Step 1: Load Data")

    data_source = st.radio(
        "Choose data source:", ["Upload CSV", "Use Sample Data"], horizontal=True
    )

    df: Optional[pd.DataFrame] = None

    if data_source == "Upload CSV":
        uploaded_file: Optional[UploadedFile] = st.file_uploader(
            "Upload transaction CSV",
            type=["csv"],
            help="CSV must contain CustomerID, InvoiceDate, and Amount columns",
        )

        if uploaded_file is not None:
            try:
                # Load data
                loader = TransactionLoader(
                    customer_col="CustomerID", date_col="InvoiceDate", amount_col="Amount"
                )
                df = loader.load_from_file(uploaded_file)
                st.success(f"✅ Loaded {len(df):,} transactions")

                # Show preview
                with st.expander("View data preview"):
                    st.dataframe(df.head(100), use_container_width=True)

            except Exception as e:
                st.error(f"❌ Error loading data: {str(e)}")

    else:  # Use Sample Data
        if st.button("Generate Sample Data"):
            with st.spinner("Generating sample transactions..."):
                try:
                    # Import and run sample data generator
                    from scripts.generate_sample_data import generate_transactions

                    df = generate_transactions(n_customers=500, start_date="2022-01-01")
                    st.success(f"✅ Generated {len(df):,} sample transactions")

                    with st.expander("View data preview"):
                        st.dataframe(df.head(100), use_container_width=True)

                except ImportError:
                    st.error(
                        "❌ Sample data generator not found. Please upload a CSV instead."
                    )
                except Exception as e:
                    st.error(f"❌ Error generating sample data: {str(e)}")

    # Show data statistics if loaded
    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transactions", f"{len(df):,}")
        col2.metric("Unique Customers", f"{df['CustomerID'].nunique():,}")
        col3.metric("Date Range", f"{(df['InvoiceDate'].max() - df['InvoiceDate'].min()).days} days")
        col4.metric("Total Revenue", f"${df['Amount'].sum():,.2f}")

    return df


def train_model_section(df: pd.DataFrame) -> Optional[Path]:
    """Model training section."""
    st.header("🤖 Step 2: Train Model")

    col1, col2 = st.columns(2)

    with col1:
        feature_type = st.selectbox(
            "Feature Set",
            ["Comprehensive (14 features)", "Simple (4 features)"],
            help="Comprehensive features provide better accuracy but take longer to compute",
        )
        use_simple = "Simple" in feature_type

    with col2:
        use_mlflow = st.checkbox("Track with MLflow", value=True)

    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model... This may take a minute."):
            try:
                # Engineer features
                engineer = FeatureEngineer()
                X, y, feature_names = engineer.build_training_features(df, simple=use_simple)

                st.info(f"Engineered {len(feature_names)} features for {len(X):,} samples")

                # Train model
                config = load_config()
                trainer = ModelTrainer(
                    model_config=config.model,
                    backtest_folds=config.training.get("backtest_folds", 3),
                    test_size=config.training.get("test_size", 0.2),
                    use_mlflow=use_mlflow,
                )

                model = trainer.train(X, y, feature_names)

                # Save model
                model_dir = Path("models")
                model_dir.mkdir(exist_ok=True)
                model_path = trainer.save_model(model_dir)

                st.success(f"✅ Model trained and saved to {model_path}")

                # Show feature importance
                if hasattr(model, "feature_importances_"):
                    st.subheader("Feature Importance")
                    importance_df = pd.DataFrame(
                        {"Feature": feature_names, "Importance": model.feature_importances_}
                    ).sort_values("Importance", ascending=False)

                    st.bar_chart(importance_df.set_index("Feature")["Importance"])

                return model_path

            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")
                return None

    return None


def predict_section(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Prediction and report generation section."""
    st.header("🔮 Step 3: Generate Predictions")

    model_path = Path("models/model.pkl")

    if not model_path.exists():
        st.warning("⚠️ No trained model found. Please train a model first.")
        return None

    col1, col2 = st.columns(2)

    with col1:
        lapse_threshold = st.slider(
            "Lapse Threshold (days)",
            min_value=30,
            max_value=180,
            value=60,
            step=10,
            help="Days without purchase before considered at-risk",
        )

    with col2:
        risk_ratio_threshold = st.slider(
            "Risk Ratio Threshold",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="Ratio of predicted to typical gap for flagging risk",
        )

    if st.button("📊 Generate Predictions", type="primary"):
        with st.spinner("Generating predictions..."):
            try:
                # Load model
                predictor = ChurnPredictor(model_path=model_path)

                # Engineer prediction features
                engineer = FeatureEngineer()
                customer_features = engineer.build_prediction_features(df)

                # Get feature names from model metadata
                import joblib

                metadata = joblib.load(model_path.parent / "metadata.pkl")
                feature_names = metadata["feature_names"]

                # Make predictions
                predictions = predictor.predict(customer_features[feature_names])

                # Generate report
                report_gen = ReportGenerator(
                    lapse_threshold_days=lapse_threshold, risk_ratio_threshold=risk_ratio_threshold
                )
                report = report_gen.generate_dataframe(customer_features, predictions)

                st.success(f"✅ Generated predictions for {len(report):,} customers")

                return report

            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")
                return None

    return None


def display_results(report: pd.DataFrame) -> None:
    """Display prediction results and insights."""
    st.header("📈 Results & Insights")

    # Summary metrics
    at_risk_count = (report["at_risk"] == True).sum()
    at_risk_pct = (at_risk_count / len(report)) * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", f"{len(report):,}")
    col2.metric("At-Risk Customers", f"{at_risk_count:,}", f"{at_risk_pct:.1f}%")
    col3.metric(
        "Avg Predicted Next Purchase", f"{report['predicted_days_until_next'].mean():.0f} days"
    )

    # Show at-risk customers
    st.subheader("🚨 At-Risk Customers")
    at_risk_df = report[report["at_risk"] == True].sort_values(
        "days_since_last_purchase", ascending=False
    )

    if len(at_risk_df) > 0:
        # Select available columns
        display_cols = ["CustomerID", "days_since_last_purchase", "predicted_days_until_next"]
        optional_cols = [
            "risk_score",
            "risk_category",
            "orders_to_date",
            "total_spent_to_date",
            "avg_amount_to_date",
        ]
        for col in optional_cols:
            if col in at_risk_df.columns:
                display_cols.append(col)

        st.dataframe(at_risk_df[display_cols].head(50), use_container_width=True)

        # Download button
        csv = at_risk_df.to_csv(index=False)
        st.download_button(
            label="💾 Download At-Risk Customers CSV",
            data=csv,
            file_name="at_risk_customers.csv",
            mime="text/csv",
        )
    else:
        st.info("No at-risk customers identified with current thresholds.")

    # Distribution plots
    st.subheader("📊 Prediction Distributions")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Days Since Last Purchase**")
        st.bar_chart(report["days_since_last_purchase"].value_counts().head(20))

    with col2:
        st.write("**Predicted Days to Next Purchase**")
        st.bar_chart(report["predicted_days_until_next"].value_counts().head(20))


def main() -> None:
    """Main dashboard application."""
    setup_page()

    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown(
            """
            This dashboard provides an interactive interface for the
            Next Purchase Predictor ML system.

            **Features:**
            - Upload transaction data
            - Train ML models
            - Generate churn predictions
            - Identify at-risk customers
            """
        )

        st.header("📖 Quick Guide")
        st.markdown(
            """
            1. **Load Data**: Upload CSV or generate sample data
            2. **Train Model**: Configure and train prediction model
            3. **Predict**: Generate at-risk customer report
            4. **Download**: Export results for action
            """
        )

    # Main workflow
    df = load_data_section()

    if df is not None:
        # Store df in session state
        st.session_state["df"] = df

        train_model_section(df)

        report = predict_section(df)

        if report is not None:
            display_results(report)


if __name__ == "__main__":
    main()
