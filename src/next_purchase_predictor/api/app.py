"""
FastAPI REST API for Next Purchase Predictor.

Provides endpoints for:
- Real-time predictions
- Model status and health checks
- Batch predictions
- Feature information
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from next_purchase_predictor import ChurnPredictor, FeatureEngineer, TransactionLoader
from next_purchase_predictor.utils.logging_config import get_logger

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Next Purchase Predictor API",
    description="Production-grade API for customer churn prediction and next purchase timing",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and metadata
MODEL_PATH = Path("models/model.pkl")
METADATA_PATH = Path("models/metadata.pkl")
model: Optional[ChurnPredictor] = None
feature_names: Optional[List[str]] = None
model_metadata: Optional[Dict] = None


# Pydantic models for request/response
class Transaction(BaseModel):
    """Single transaction record."""

    customer_id: str = Field(..., description="Unique customer identifier")
    date: str = Field(..., description="Transaction date (YYYY-MM-DD or ISO format)")
    amount: float = Field(..., gt=0, description="Transaction amount (must be positive)")

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        """Validate date format."""
        try:
            pd.to_datetime(v)
            return v
        except Exception as e:
            raise ValueError(f"Invalid date format: {v}. Expected YYYY-MM-DD or ISO format") from e


class PredictionRequest(BaseModel):
    """Request for single customer prediction."""

    transactions: List[Transaction] = Field(
        ..., min_length=1, description="List of customer transactions"
    )
    lapse_threshold_days: int = Field(
        60, ge=1, le=365, description="Days threshold for at-risk flagging"
    )
    risk_ratio_threshold: float = Field(
        1.0, ge=0.1, le=10.0, description="Risk ratio threshold"
    )


class BatchPredictionRequest(BaseModel):
    """Request for batch predictions on multiple customers."""

    customers: Dict[str, List[Transaction]] = Field(
        ..., description="Dictionary mapping customer_id to list of transactions"
    )
    lapse_threshold_days: int = Field(60, ge=1, le=365)
    risk_ratio_threshold: float = Field(1.0, ge=0.1, le=10.0)


class PredictionResponse(BaseModel):
    """Response for prediction request."""

    customer_id: str
    predicted_days_until_next: float
    days_since_last_purchase: int
    last_purchase_date: str
    at_risk: bool
    risk_score: float
    risk_category: str
    confidence: Optional[float] = None


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions."""

    predictions: List[PredictionResponse]
    total_customers: int
    at_risk_count: int
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_path: Optional[str] = None
    feature_count: Optional[int] = None
    model_type: Optional[str] = None
    trained_at: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Model information response."""

    model_type: str
    feature_names: List[str]
    feature_count: int
    trained_at: str
    training_config: Dict


# Startup and shutdown events
@app.on_event("startup")
async def load_model() -> None:
    """Load model on startup."""
    global model, feature_names, model_metadata

    try:
        if MODEL_PATH.exists() and METADATA_PATH.exists():
            logger.info(f"Loading model from {MODEL_PATH}")
            model = ChurnPredictor(model_path=MODEL_PATH)
            model_metadata = joblib.load(METADATA_PATH)
            feature_names = model_metadata.get("feature_names", [])
            logger.info(f"Model loaded successfully with {len(feature_names)} features")
        else:
            logger.warning(
                f"Model not found at {MODEL_PATH}. "
                "API will start but predictions will fail until model is available."
            )
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Don't fail startup - allow health checks to report the issue


@app.on_event("shutdown")
async def shutdown() -> None:
    """Cleanup on shutdown."""
    logger.info("Shutting down API")


# Helper functions
def transactions_to_dataframe(transactions: List[Transaction]) -> pd.DataFrame:
    """Convert transaction list to DataFrame."""
    return pd.DataFrame(
        [
            {
                "CustomerID": t.customer_id,
                "InvoiceDate": pd.to_datetime(t.date),
                "Amount": t.amount,
            }
            for t in transactions
        ]
    )


def ensure_model_loaded() -> None:
    """Ensure model is loaded, raise HTTPException if not."""
    if model is None or feature_names is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please check server logs.",
        )


# API Endpoints
@app.get("/", tags=["General"])
async def root() -> Dict[str, str]:
    """Root endpoint with API information."""
    return {
        "name": "Next Purchase Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns model status and metadata.
    """
    is_loaded = model is not None and feature_names is not None

    return HealthResponse(
        status="healthy" if is_loaded else "degraded",
        model_loaded=is_loaded,
        model_path=str(MODEL_PATH) if MODEL_PATH.exists() else None,
        feature_count=len(feature_names) if feature_names else None,
        model_type=model_metadata.get("model_type") if model_metadata else None,
        trained_at=model_metadata.get("trained_at") if model_metadata else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info() -> ModelInfoResponse:
    """
    Get detailed model information.

    Returns:
        Model metadata including features, type, and training configuration
    """
    ensure_model_loaded()

    if model_metadata is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata not available",
        )

    return ModelInfoResponse(
        model_type=model_metadata.get("model_type", "unknown"),
        feature_names=feature_names or [],
        feature_count=len(feature_names) if feature_names else 0,
        trained_at=model_metadata.get("trained_at", "unknown"),
        training_config=model_metadata.get("config", {}),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Generate prediction for a single customer.

    Args:
        request: Customer transactions and threshold parameters

    Returns:
        Prediction with risk assessment

    Raises:
        HTTPException: If model not loaded or prediction fails
    """
    ensure_model_loaded()

    try:
        start_time = datetime.utcnow()

        # Convert transactions to DataFrame
        df = transactions_to_dataframe(request.transactions)

        # Engineer features
        engineer = FeatureEngineer()
        customer_features = engineer.build_prediction_features(df)

        if len(customer_features) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid customer features could be extracted from transactions",
            )

        # Get first customer (should be only one)
        customer_row = customer_features.iloc[0]
        customer_id = customer_row["CustomerID"]

        # Make prediction
        features_for_prediction = customer_row[feature_names].values.reshape(1, -1)
        predicted_days = model.predict(features_for_prediction)[0]

        # Calculate risk metrics
        days_since_last = (
            pd.Timestamp(datetime.utcnow().date()) - customer_row["InvoiceDate"]
        ).days
        risk_score = days_since_last / predicted_days if predicted_days > 0 else float("inf")

        # Determine at-risk status
        at_risk_absolute = days_since_last >= request.lapse_threshold_days
        at_risk_ratio = risk_score >= request.risk_ratio_threshold
        at_risk = at_risk_absolute or at_risk_ratio

        # Categorize risk
        if risk_score < 0.5:
            risk_category = "Low"
        elif risk_score < 1.0:
            risk_category = "Medium"
        elif risk_score < 1.5:
            risk_category = "High"
        else:
            risk_category = "Critical"

        processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        logger.info(
            f"Prediction generated for customer {customer_id} in {processing_time:.2f}ms"
        )

        return PredictionResponse(
            customer_id=str(customer_id),
            predicted_days_until_next=float(predicted_days),
            days_since_last_purchase=int(days_since_last),
            last_purchase_date=str(customer_row["InvoiceDate"].date()),
            at_risk=bool(at_risk),
            risk_score=float(risk_score),
            risk_category=risk_category,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        ) from e


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Generate predictions for multiple customers in batch.

    Args:
        request: Multiple customer transactions with threshold parameters

    Returns:
        Batch predictions with summary statistics

    Raises:
        HTTPException: If model not loaded or prediction fails
    """
    ensure_model_loaded()

    try:
        start_time = datetime.utcnow()

        # Combine all transactions
        all_transactions = []
        for customer_id, transactions in request.customers.items():
            all_transactions.extend(transactions)

        if not all_transactions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="No transactions provided"
            )

        # Convert to DataFrame
        df = transactions_to_dataframe(all_transactions)

        # Engineer features
        engineer = FeatureEngineer()
        customer_features = engineer.build_prediction_features(df)

        # Make predictions
        features_for_prediction = customer_features[feature_names].values
        predictions_array = model.predict(features_for_prediction)

        # Generate individual predictions
        predictions = []
        today = pd.Timestamp(datetime.utcnow().date())

        for idx, (_, row) in enumerate(customer_features.iterrows()):
            predicted_days = predictions_array[idx]
            days_since_last = (today - row["InvoiceDate"]).days
            risk_score = days_since_last / predicted_days if predicted_days > 0 else float("inf")

            at_risk = (
                days_since_last >= request.lapse_threshold_days
                or risk_score >= request.risk_ratio_threshold
            )

            if risk_score < 0.5:
                risk_category = "Low"
            elif risk_score < 1.0:
                risk_category = "Medium"
            elif risk_score < 1.5:
                risk_category = "High"
            else:
                risk_category = "Critical"

            predictions.append(
                PredictionResponse(
                    customer_id=str(row["CustomerID"]),
                    predicted_days_until_next=float(predicted_days),
                    days_since_last_purchase=int(days_since_last),
                    last_purchase_date=str(row["InvoiceDate"].date()),
                    at_risk=bool(at_risk),
                    risk_score=float(risk_score),
                    risk_category=risk_category,
                )
            )

        at_risk_count = sum(1 for p in predictions if p.at_risk)
        processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000

        logger.info(
            f"Batch prediction generated for {len(predictions)} customers "
            f"in {processing_time:.2f}ms"
        )

        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            at_risk_count=at_risk_count,
            processing_time_ms=processing_time,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}",
        ) from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
