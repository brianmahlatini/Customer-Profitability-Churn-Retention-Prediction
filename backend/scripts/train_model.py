from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - exercised only when xgboost is absent
    XGBClassifier = None

from backend.app.ml.data import DataConfig, assign_customer_segments, generate_customer_dataset
from backend.app.ml.explain import calibration_bins, intervention_value, retention_action
from backend.app.ml.features import MODEL_FEATURES, TARGET, build_preprocessor, feature_catalog

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "app" / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "churn_retention_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
CUSTOMER_JSON_PATH = ARTIFACT_DIR / "scored_customers.json"
CUSTOMER_CSV_PATH = ARTIFACT_DIR / "scored_customers.csv"
RAW_CUSTOMER_CSV_PATH = ARTIFACT_DIR / "synthetic_customers.csv"


def build_models() -> dict[str, Pipeline]:
    models = {
        "LogisticRegression baseline": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1200,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            ]
        )
    }
    if XGBClassifier is not None:
        models["XGBoost stronger_model"] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=180,
                        max_depth=3,
                        learning_rate=0.055,
                        subsample=0.88,
                        colsample_bytree=0.86,
                        min_child_weight=4,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=2,
                    ),
                ),
            ]
        )
    return models


def profit_at_top_k(frame: pd.DataFrame, scores: np.ndarray, k_fraction: float = 0.15) -> dict[str, float]:
    k = max(1, int(len(frame) * k_fraction))
    ranked = frame.assign(score=scores).sort_values("score", ascending=False).head(k).copy()
    ranked["expected_intervention_value"] = ranked.apply(intervention_value, axis=1)
    return {
        "targeted_customers": int(k),
        "expected_value": round(float(ranked["expected_intervention_value"].sum()), 2),
        "avg_value_per_customer": round(float(ranked["expected_intervention_value"].mean()), 2),
    }


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probabilities = model.predict_proba(x_test)[:, 1]
    threshold = choose_recall_threshold(y_test.to_numpy(), probabilities, minimum_recall=0.72)
    predictions = (probabilities >= threshold).astype(int)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probabilities)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "precision": round(float(report["1"]["precision"]), 4),
        "f1": round(float(report["1"]["f1-score"]), 4),
        "brier_score": round(float(brier_score_loss(y_test, probabilities)), 4),
        "decision_threshold": round(float(threshold), 4),
        "calibration": calibration_bins(y_test.to_numpy(), probabilities),
    }


def choose_recall_threshold(y_true: np.ndarray, probabilities: np.ndarray, minimum_recall: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    viable = np.where(recall[:-1] >= minimum_recall)[0]
    if len(viable) == 0:
        return 0.5
    best = viable[np.argmax(precision[:-1][viable])]
    return float(thresholds[best])


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    customers = generate_customer_dataset(DataConfig(customers=1600, seed=42))
    train_frame, test_frame = train_test_split(
        customers,
        test_size=0.24,
        stratify=customers[TARGET],
        random_state=42,
    )
    x_train, y_train = train_frame[MODEL_FEATURES], train_frame[TARGET]
    x_test, y_test = test_frame[MODEL_FEATURES], test_frame[TARGET]

    model_results: list[dict] = []
    trained_models: dict[str, Pipeline] = {}
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        if name.startswith("XGBoost"):
            model = CalibratedClassifierCV(model, method="isotonic", cv=3)
            model.fit(x_train, y_train)
        trained_models[name] = model
        model_results.append(evaluate_model(name, model, x_test, y_test))

    selected_result = max(model_results, key=lambda item: (item["pr_auc"], item["roc_auc"]))
    selected_model_name = selected_result["model"]
    selected_model = trained_models[selected_model_name]

    scored = customers.copy()
    scored["churn_probability"] = selected_model.predict_proba(scored[MODEL_FEATURES])[:, 1].round(4)
    scored["customer_value_segment"] = assign_customer_segments(scored)
    scored["recommended_action"] = scored.apply(retention_action, axis=1)
    scored["expected_intervention_value"] = scored.apply(intervention_value, axis=1)

    test_with_scores = test_frame.copy()
    test_with_scores["churn_probability"] = selected_model.predict_proba(x_test)[:, 1]
    value_metrics = profit_at_top_k(test_with_scores, test_with_scores["churn_probability"].to_numpy())

    metrics = {
        "selected_model": selected_model_name,
        "target": "churned_next_90d",
        "business_objective": "Prioritise profitable retention interventions for customers with high churn risk.",
        "model_comparison": model_results,
        "financial_value_at_top_15_percent": value_metrics,
        "feature_groups": feature_catalog(),
        "dataset": {
            "customers": int(len(customers)),
            "churn_rate": round(float(customers[TARGET].mean()), 4),
            "profitable_customer_rate": round(float((customers["estimated_profit_12m"] > 0).mean()), 4),
            "total_estimated_profit": round(float(customers["estimated_profit_12m"].sum()), 2),
        },
    }

    joblib.dump(
        {
            "model": selected_model,
            "model_name": selected_model_name,
            "features": MODEL_FEATURES,
            "target": TARGET,
        },
        MODEL_PATH,
    )
    RAW_CUSTOMER_CSV_PATH.write_text(customers.to_csv(index=False), encoding="utf-8")
    CUSTOMER_CSV_PATH.write_text(scored.to_csv(index=False), encoding="utf-8")
    CUSTOMER_JSON_PATH.write_text(scored.to_json(orient="records", indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

