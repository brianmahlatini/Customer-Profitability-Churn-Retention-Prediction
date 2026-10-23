from __future__ import annotations

import numpy as np
import pandas as pd


REASON_LABELS = {
    "days_since_last_purchase": "long time since last purchase",
    "complaint_count_90d": "recent complaints",
    "support_tickets_90d": "high support demand",
    "returns_rate": "elevated return rate",
    "email_open_rate": "low email engagement",
    "campaign_click_rate": "low campaign engagement",
    "app_sessions_30d": "low digital engagement",
    "nps_score": "low satisfaction score",
    "profit_margin": "thin profit margin",
    "purchase_frequency_90d": "reduced purchase frequency",
}


def top_reason_codes(row: pd.Series, reference: pd.DataFrame, limit: int = 4) -> list[dict[str, str | float]]:
    """Fallback reason-code explainer used when SHAP is unavailable at runtime."""
    direction = {
        "days_since_last_purchase": 1,
        "complaint_count_90d": 1,
        "support_tickets_90d": 1,
        "returns_rate": 1,
        "email_open_rate": -1,
        "campaign_click_rate": -1,
        "app_sessions_30d": -1,
        "nps_score": -1,
        "profit_margin": -1,
        "purchase_frequency_90d": -1,
    }
    scores: list[dict[str, str | float]] = []
    for feature, sign in direction.items():
        std = max(float(reference[feature].std()), 1e-6)
        z_score = (float(row[feature]) - float(reference[feature].mean())) / std
        risk_score = z_score * sign
        if risk_score > 0:
            scores.append(
                {
                    "feature": feature,
                    "reason": REASON_LABELS[feature],
                    "impact": round(float(risk_score), 3),
                }
            )
    return sorted(scores, key=lambda item: item["impact"], reverse=True)[:limit]


def retention_action(row: pd.Series) -> str:
    if row["estimated_profit_12m"] < 0:
        return "Protect margin: reduce discounts, move to lower-cost service, and avoid expensive win-back offers."
    if row["complaint_count_90d"] >= 2 or row["nps_score"] < 20:
        return "Prioritise service recovery with a senior support callback and issue-specific credit."
    if row["days_since_last_purchase"] > 60:
        return "Trigger a personalised reactivation offer tied to the customer's preferred channel."
    if row["email_open_rate"] < 0.22 and row["app_sessions_30d"] < 3:
        return "Refresh contact strategy with mobile-first messaging and reduced email frequency."
    if row["profit_margin"] > 0.22:
        return "Offer loyalty benefits or bundle incentives to defend a profitable relationship."
    return "Monitor with standard lifecycle retention and next-best-offer messaging."


def intervention_value(row: pd.Series) -> float:
    retention_lift = 0.18
    contact_cost = 18 if row["estimated_profit_12m"] > 0 else 6
    expected_saved_profit = max(float(row["estimated_profit_12m"]), 0) * float(row["churn_probability"]) * retention_lift
    return round(expected_saved_profit - contact_cost, 2)


def calibration_bins(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0, 1, bins + 1)
    output: list[dict[str, float]] = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (y_score >= lower) & (y_score < upper if upper < 1 else y_score <= upper)
        if not mask.any():
            continue
        output.append(
            {
                "lower": round(float(lower), 2),
                "upper": round(float(upper), 2),
                "mean_predicted": round(float(y_score[mask].mean()), 4),
                "actual_churn_rate": round(float(y_true[mask].mean()), 4),
                "customers": int(mask.sum()),
            }
        )
    return output

