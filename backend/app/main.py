from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

try:
    from app.ml.service import RetentionScoringService
except ModuleNotFoundError:  # Allows root-level pytest imports.
    from backend.app.ml.service import RetentionScoringService

app = FastAPI(
    title="Customer Profitability, Churn & Retention Prediction API",
    version="1.0.0",
    description="Customer-level churn risk, profitability segmentation, explainability, and retention action API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = RetentionScoringService()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_loaded": str(service.is_ready).lower()}


@app.get("/api/ml/features")
def feature_catalog() -> dict[str, list[str]]:
    return service.feature_catalog()


@app.get("/api/ml/metrics")
def metrics() -> dict:
    return service.metrics()


@app.get("/api/customers")
def customers(limit: int = Query(default=50, ge=1, le=250)) -> list[dict]:
    return service.customers(limit=limit)


@app.get("/api/segments")
def segments() -> dict:
    return service.segment_summary()


@app.get("/api/customer-risk/{customer_id}")
def customer_risk(customer_id: str) -> dict:
    result = service.customer_risk(customer_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} was not found.")
    return result


@app.get("/api/retention/opportunities")
def retention_opportunities(limit: int = Query(default=25, ge=1, le=200)) -> list[dict]:
    return service.retention_opportunities(limit=limit)

