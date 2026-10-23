from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

try:
    from app.ml.data import assign_customer_segments
    from app.ml.explain import intervention_value, retention_action, top_reason_codes
    from app.ml.features import feature_catalog
except ModuleNotFoundError:  # Allows root-level pytest imports.
    from backend.app.ml.data import assign_customer_segments
    from backend.app.ml.explain import intervention_value, retention_action, top_reason_codes
    from backend.app.ml.features import feature_catalog

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "churn_retention_model.joblib"
CUSTOMER_PATH = ARTIFACT_DIR / "scored_customers.json"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


class RetentionScoringService:
    def __init__(self) -> None:
        self.model_bundle = None
        self.scored_customers = pd.DataFrame()
        self._metrics: dict = {}
        self.reload()

    @property
    def is_ready(self) -> bool:
        return self.model_bundle is not None and not self.scored_customers.empty

    def reload(self) -> None:
        if MODEL_PATH.exists():
            self.model_bundle = joblib.load(MODEL_PATH)
        if CUSTOMER_PATH.exists():
            self.scored_customers = pd.read_json(CUSTOMER_PATH)
        if METRICS_PATH.exists():
            self._metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def _require_ready(self) -> None:
        if not self.is_ready:
            raise RuntimeError("Model artifacts are missing. Run `python -m backend.scripts.train_model` first.")

    def feature_catalog(self) -> dict[str, list[str]]:
        return feature_catalog()

    def metrics(self) -> dict:
        self._require_ready()
        return self._metrics

    def customers(self, limit: int = 50) -> list[dict]:
        self._require_ready()
        columns = [
            "customer_id",
            "segment",
            "region",
            "loyalty_tier",
            "gross_revenue_12m",
            "estimated_profit_12m",
            "churn_probability",
            "customer_value_segment",
            "recommended_action",
            "expected_intervention_value",
        ]
        return self.scored_customers.sort_values(
            ["expected_intervention_value", "churn_probability"], ascending=False
        )[columns].head(limit).to_dict(orient="records")

    def segment_summary(self) -> dict:
        self._require_ready()
        frame = self.scored_customers.copy()
        grouped = (
            frame.groupby("customer_value_segment")
            .agg(
                customers=("customer_id", "count"),
                avg_churn_probability=("churn_probability", "mean"),
                total_profit=("estimated_profit_12m", "sum"),
                avg_intervention_value=("expected_intervention_value", "mean"),
            )
            .round(3)
            .reset_index()
        )
        return {
            "segments": grouped.to_dict(orient="records"),
            "portfolio": {
                "customers": int(len(frame)),
                "total_profit": round(float(frame["estimated_profit_12m"].sum()), 2),
                "mean_churn_probability": round(float(frame["churn_probability"].mean()), 4),
                "profitable_customers": int((frame["estimated_profit_12m"] > 0).sum()),
            },
        }

    def customer_risk(self, customer_id: str) -> dict | None:
        self._require_ready()
        matches = self.scored_customers[self.scored_customers["customer_id"] == customer_id]
        if matches.empty:
            return None
        row = matches.iloc[0]
        return {
            "customer": row.to_dict(),
            "reason_codes": top_reason_codes(row, self.scored_customers),
            "recommended_action": retention_action(row),
            "expected_intervention_value": intervention_value(row),
        }

    def retention_opportunities(self, limit: int = 25) -> list[dict]:
        self._require_ready()
        frame = self.scored_customers.copy()
        frame["customer_value_segment"] = assign_customer_segments(frame)
        frame["recommended_action"] = frame.apply(retention_action, axis=1)
        frame["expected_intervention_value"] = frame.apply(intervention_value, axis=1)
        columns = [
            "customer_id",
            "segment",
            "region",
            "loyalty_tier",
            "gross_revenue_12m",
            "estimated_profit_12m",
            "profit_margin",
            "churn_probability",
            "customer_value_segment",
            "recommended_action",
            "expected_intervention_value",
        ]
        return (
            frame[frame["expected_intervention_value"] > 0]
            .sort_values(["expected_intervention_value", "estimated_profit_12m"], ascending=False)
            .head(limit)[columns]
            .to_dict(orient="records")
        )

