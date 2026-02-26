"""
FastAPI serving endpoint for the Olist late delivery risk model.

Endpoints:
    POST /predict  — Score a single order for late delivery risk
    GET  /health   — Model metadata + live monitoring status

Usage:
    uvicorn src.serve:app --host 0.0.0.0 --port 8000
    # or from project root:
    python -m uvicorn src.serve:app --host 0.0.0.0 --port 8000

Author: Rishi
"""

import os
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# App + model loading
# ---------------------------------------------------------------------------

MODEL_PATH = os.environ.get("MODEL_PATH", "models/lgbm_model.pkl")
MODEL_VERSION = "1.0.0"
TRAINING_DATE = "2025-06-24"  # When the model was last trained
TRAINING_LATE_RATE = 0.071     # Late rate in the training set

app = FastAPI(
    title="Late Delivery Risk Prediction",
    description="Predicts whether an Olist order will arrive after the estimated delivery date.",
    version=MODEL_VERSION,
)

# Load model at startup
_model_bundle = None
_explainer = None
_feature_names = None


def get_model():
    global _model_bundle, _explainer, _feature_names
    if _model_bundle is None:
        with open(MODEL_PATH, "rb") as f:
            _model_bundle = pickle.load(f)
        _feature_names = _model_bundle["model"].feature_name_
        _explainer = shap.TreeExplainer(_model_bundle["model"])
    return _model_bundle, _explainer, _feature_names


# Live late rate tracker (in-memory; production would use a database)
_prediction_log = []


# ---------------------------------------------------------------------------
# Region pairs with known low AUC (from error analysis)
# ---------------------------------------------------------------------------
LOW_AUC_ROUTES = {
    ("SE", "SE"), ("SE", "S"), ("S", "SE"), ("SE", "CO"),
    ("S", "S"), ("SE", "N"), ("NE", "SE"), ("CO", "SE"),
}

VALID_REGIONS = {"N", "NE", "CO", "SE", "S"}


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class OrderInput(BaseModel):
    """Input schema for a single order prediction."""
    seller_historical_late_rate: Optional[float] = Field(
        None, ge=0, le=1,
        description="Seller's historical late delivery rate (0-1). Null if first-time seller."
    )
    seller_historical_order_count: float = Field(
        ..., ge=0,
        description="Number of prior orders completed by this seller."
    )
    seller_region: str = Field(
        ..., min_length=1, max_length=3,
        description="Seller's macro-region: N, NE, CO, SE, or S."
    )
    customer_region: str = Field(
        ..., min_length=1, max_length=3,
        description="Customer's macro-region: N, NE, CO, SE, or S."
    )
    total_price: float = Field(..., ge=0, description="Total item price (BRL).")
    payment_value: float = Field(..., ge=0, description="Total payment value (BRL).")
    payment_installments: int = Field(..., ge=1, description="Number of payment installments.")
    is_credit_card: int = Field(..., ge=0, le=1, description="1 if primary payment is credit card.")
    is_boleto: int = Field(..., ge=0, le=1, description="1 if primary payment is boleto.")
    n_items: int = Field(..., ge=1, description="Number of items in the order.")
    n_sellers: int = Field(..., ge=1, description="Number of distinct sellers in the order.")
    purchase_dow: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday).")
    purchase_month: int = Field(..., ge=1, le=12, description="Month of purchase (1-12).")
    purchase_hour: int = Field(..., ge=0, le=23, description="Hour of purchase (0-23).")
    approval_lag_minutes: float = Field(..., ge=0, description="Minutes between purchase and payment approval.")
    max_length_cm: float = Field(0, ge=0, description="Max product length (cm).")
    max_height_cm: float = Field(0, ge=0, description="Max product height (cm).")
    max_width_cm: float = Field(0, ge=0, description="Max product width (cm).")
    volumetric_weight: float = Field(0, ge=0, description="Volumetric weight (L×W×H/5000).")
    same_region: Optional[int] = Field(
        None, ge=0, le=1,
        description="1 if seller and customer are in the same region. Auto-computed if null."
    )

    @field_validator("seller_region", "customer_region")
    @classmethod
    def validate_region(cls, v):
        v = v.upper()
        if v not in VALID_REGIONS:
            raise ValueError(f"Region must be one of {VALID_REGIONS}, got '{v}'")
        return v


class PredictionExplanation(BaseModel):
    """Explanation for a single prediction."""
    feature: str
    value: float
    shap_value: float
    direction: str  # "increases risk" or "decreases risk"


class PredictionOutput(BaseModel):
    """Output schema for a prediction."""
    model_config = {"protected_namespaces": ()}

    is_late_prediction: bool
    probability: float = Field(..., description="Probability of late delivery (0-1).")
    threshold: float = Field(..., description="Decision threshold used.")
    model_confidence: str = Field(
        ..., description="LOW, MEDIUM, or HIGH — based on data quality signals."
    )
    confidence_reason: str = Field(
        ..., description="Why the confidence level was assigned."
    )
    plain_english: str = Field(
        ..., description="Human-readable explanation of the prediction."
    )
    top_risk_factors: list[PredictionExplanation] = Field(
        ..., description="Top 3 SHAP-based risk factors."
    )


class HealthOutput(BaseModel):
    """Output schema for the health endpoint."""
    model_config = {"protected_namespaces": ()}

    status: str
    model_version: str
    training_date: str
    training_late_rate: float
    predictions_served: int
    live_late_rate_estimate: Optional[float]
    drift_warning: Optional[str]
    uptime_seconds: float


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

_start_time = time.time()


@app.on_event("startup")
def startup():
    """Pre-load the model and SHAP explainer on startup."""
    get_model()
    print(f"Model loaded from {MODEL_PATH}")
    print(f"Features: {_feature_names}")


# ---------------------------------------------------------------------------
# /predict endpoint
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictionOutput)
def predict(order: OrderInput):
    """Score a single order for late delivery risk.

    Returns the binary prediction, probability, confidence level,
    and SHAP-based plain-English explanation.
    """
    bundle, explainer, feature_names = get_model()
    model = bundle["model"]
    threshold = bundle["threshold"]

    # --- Build feature vector ---
    # Handle null seller_late_rate (first-time seller)
    slr = order.seller_historical_late_rate
    if slr is None:
        slr = 0.068  # Global median as conservative prior

    # Auto-compute same_region if not provided
    same_region = order.same_region
    if same_region is None:
        same_region = 1 if order.seller_region == order.customer_region else 0

    # Build one-hot region columns
    seller_reg = order.seller_region.upper()
    customer_reg = order.customer_region.upper()

    features = {
        "seller_historical_late_rate": slr,
        "seller_historical_order_count": order.seller_historical_order_count,
        "max_length_cm": order.max_length_cm,
        "max_height_cm": order.max_height_cm,
        "max_width_cm": order.max_width_cm,
        "total_price": order.total_price,
        "volumetric_weight": order.volumetric_weight,
        "purchase_dow": order.purchase_dow,
        "purchase_month": order.purchase_month,
        "purchase_hour": order.purchase_hour,
        "approval_lag_minutes": order.approval_lag_minutes,
        "n_items": order.n_items,
        "n_sellers": order.n_sellers,
        "payment_installments": order.payment_installments,
        "payment_value": order.payment_value,
        "is_credit_card": order.is_credit_card,
        "is_boleto": order.is_boleto,
        "same_region": same_region,
        # Region one-hots
        "seller_reg_CO": 1 if seller_reg == "CO" else 0,
        "seller_reg_N": 1 if seller_reg == "N" else 0,
        "seller_reg_NE": 1 if seller_reg == "NE" else 0,
        "seller_reg_S": 1 if seller_reg == "S" else 0,
        "seller_reg_SE": 1 if seller_reg == "SE" else 0,
        "cust_reg_CO": 1 if customer_reg == "CO" else 0,
        "cust_reg_N": 1 if customer_reg == "N" else 0,
        "cust_reg_NE": 1 if customer_reg == "NE" else 0,
        "cust_reg_S": 1 if customer_reg == "S" else 0,
        "cust_reg_SE": 1 if customer_reg == "SE" else 0,
    }

    # Ensure column order matches model
    X = pd.DataFrame([features])[feature_names]

    # --- Predict ---
    prob = float(model.predict_proba(X)[:, 1][0])
    is_late = prob >= threshold

    # --- SHAP explanation ---
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    # Top 3 risk factors by absolute SHAP value
    abs_sv = np.abs(sv)
    top3_idx = np.argsort(abs_sv)[::-1][:3]
    top_factors = []
    for i in top3_idx:
        fname = feature_names[i]
        top_factors.append(PredictionExplanation(
            feature=fname,
            value=float(X.iloc[0, i]),
            shap_value=round(float(sv[i]), 4),
            direction="increases risk" if sv[i] > 0 else "decreases risk",
        ))

    # --- Plain English ---
    parts = []
    for f in top_factors:
        readable = f.feature.replace("_", " ").replace("seller reg ", "seller region=").replace("cust reg ", "customer region=")
        parts.append(f"{readable} {f.direction} ({f.shap_value:+.3f})")

    if is_late:
        plain = f"This order is flagged as HIGH RISK for late delivery (P={prob:.1%}). "
    else:
        plain = f"This order is predicted ON-TIME (P(late)={prob:.1%}). "
    plain += f"Key factors: {'; '.join(parts)}."

    # --- Confidence level ---
    confidence, reason = _compute_confidence(order, seller_reg, customer_reg)

    # --- Log for live monitoring ---
    _prediction_log.append({"prob": prob, "prediction": int(is_late), "ts": time.time()})

    return PredictionOutput(
        is_late_prediction=is_late,
        probability=round(prob, 4),
        threshold=round(threshold, 4),
        model_confidence=confidence,
        confidence_reason=reason,
        plain_english=plain,
        top_risk_factors=top_factors,
    )


def _compute_confidence(order: OrderInput, seller_reg: str, customer_reg: str):
    """Determine model confidence: LOW, MEDIUM, or HIGH."""
    # LOW: seller has insufficient history or rate is missing
    if order.seller_historical_late_rate is None:
        return "LOW", "First-time seller — no historical late rate available."
    if order.seller_historical_order_count < 10:
        return "LOW", f"Seller has only {int(order.seller_historical_order_count)} prior orders (need 10+ for reliable rate)."

    # MEDIUM: region pair has known low AUC from error analysis
    route = (seller_reg, customer_reg)
    if route in LOW_AUC_ROUTES:
        return "MEDIUM", f"Route {seller_reg}→{customer_reg} has historically poor model discrimination (AUC<0.55)."

    return "HIGH", "Seller has sufficient history and this route has reliable model performance."


# ---------------------------------------------------------------------------
# /health endpoint
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthOutput)
def health():
    """Model health check with live drift monitoring."""
    uptime = time.time() - _start_time
    n_predictions = len(_prediction_log)

    # Compute live late rate estimate from recent predictions
    live_rate = None
    drift_warning = None
    if n_predictions >= 50:
        recent = _prediction_log[-500:]  # Last 500 predictions
        live_rate = np.mean([p["prob"] for p in recent])
        deviation = abs(live_rate - TRAINING_LATE_RATE)
        if deviation > 0.02:  # >2pp deviation
            drift_warning = (
                f"Live predicted late rate ({live_rate:.3f}) deviates "
                f">{deviation:.1%} from training rate ({TRAINING_LATE_RATE:.3f}). "
                f"Consider retraining on recent data."
            )

    return HealthOutput(
        status="healthy",
        model_version=MODEL_VERSION,
        training_date=TRAINING_DATE,
        training_late_rate=TRAINING_LATE_RATE,
        predictions_served=n_predictions,
        live_late_rate_estimate=round(live_rate, 4) if live_rate is not None else None,
        drift_warning=drift_warning,
        uptime_seconds=round(uptime, 1),
    )


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    """Return field-specific error messages for validation failures."""
    errors = []
    for err in exc.errors():
        field = " → ".join(str(loc) for loc in err.get("loc", []))
        errors.append({
            "field": field,
            "message": err.get("msg", "Invalid value"),
            "type": err.get("type", "value_error"),
        })
    return JSONResponse(status_code=422, content={"status": "error", "errors": errors})
