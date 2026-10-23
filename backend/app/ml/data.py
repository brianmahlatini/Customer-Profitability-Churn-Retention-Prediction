from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


RANDOM_SEED = 42


@dataclass(frozen=True)
class DataConfig:
    customers: int = 1600
    seed: int = RANDOM_SEED


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-value))


def generate_customer_dataset(config: DataConfig | None = None) -> pd.DataFrame:
    """Create deterministic customer-level commercial, service, and engagement data."""
    config = config or DataConfig()
    rng = np.random.default_rng(config.seed)
    n = config.customers

    segments = rng.choice(["consumer", "small_business", "enterprise"], size=n, p=[0.58, 0.28, 0.14])
    regions = rng.choice(["north", "south", "east", "west", "central"], size=n, p=[0.21, 0.19, 0.2, 0.22, 0.18])
    channels = rng.choice(["web", "mobile", "branch", "partner"], size=n, p=[0.38, 0.34, 0.16, 0.12])
    loyalty_tiers = rng.choice(["none", "silver", "gold", "platinum"], size=n, p=[0.43, 0.31, 0.19, 0.07])

    tenure_months = rng.integers(1, 97, size=n)
    base_orders = rng.gamma(shape=2.2, scale=1.25, size=n)
    tier_lift = pd.Series(loyalty_tiers).map({"none": 0.75, "silver": 1.0, "gold": 1.35, "platinum": 1.75}).to_numpy()
    segment_lift = pd.Series(segments).map({"consumer": 1.0, "small_business": 1.45, "enterprise": 2.4}).to_numpy()

    purchase_frequency_90d = np.clip(base_orders * tier_lift * segment_lift + rng.normal(0, 0.7, n), 0, None)
    avg_order_value = np.clip(
        rng.normal(92, 28, n) * segment_lift * rng.uniform(0.82, 1.28, n),
        18,
        None,
    )
    gross_revenue_12m = np.clip(purchase_frequency_90d * 4 * avg_order_value * rng.uniform(0.78, 1.36, n), 0, None)
    discount_rate = np.clip(rng.beta(2.0, 8.0, n) + (loyalty_tiers == "none") * 0.035, 0, 0.55)
    discounts_12m = gross_revenue_12m * discount_rate
    cogs_12m = gross_revenue_12m * rng.uniform(0.39, 0.63, n)
    returns_rate = np.clip(rng.beta(1.4, 12.0, n) + (channels == "web") * 0.015, 0, 0.45)
    returns_value_12m = gross_revenue_12m * returns_rate

    complaint_count_90d = rng.poisson(np.clip(0.18 + returns_rate * 6 + (channels == "partner") * 0.2, 0, 4), n)
    support_tickets_90d = complaint_count_90d + rng.poisson(0.45 + (segments == "enterprise") * 0.35, n)
    service_cost_12m = 22 + support_tickets_90d * rng.uniform(16, 44, n) + (segments == "enterprise") * rng.uniform(80, 260, n)
    acquisition_cost_allocated = rng.uniform(18, 160, n) / np.sqrt(np.clip(tenure_months, 1, None))

    email_open_rate = np.clip(rng.beta(2.6, 4.8, n) + (loyalty_tiers == "platinum") * 0.1, 0, 1)
    app_sessions_30d = rng.poisson(np.clip(purchase_frequency_90d * 1.9 + email_open_rate * 6, 0.1, None), n)
    campaign_click_rate = np.clip(email_open_rate * rng.uniform(0.12, 0.42, n), 0, 1)
    days_since_last_purchase = np.clip(
        rng.gamma(2.4, 17, n) - purchase_frequency_90d * 4 + complaint_count_90d * 5,
        0,
        260,
    )
    nps_score = np.clip(
        rng.normal(44, 24, n)
        + email_open_rate * 22
        - complaint_count_90d * 8
        - returns_rate * 34
        + (loyalty_tiers == "platinum") * 12,
        -100,
        100,
    )

    estimated_profit_12m = (
        gross_revenue_12m
        - cogs_12m
        - discounts_12m
        - returns_value_12m
        - service_cost_12m
        - acquisition_cost_allocated
    )
    profit_margin = np.divide(
        estimated_profit_12m,
        np.maximum(gross_revenue_12m, 1),
    )

    churn_logit = (
        -2.25
        + days_since_last_purchase * 0.016
        + complaint_count_90d * 0.34
        + support_tickets_90d * 0.07
        + returns_rate * 1.65
        - email_open_rate * 1.15
        - app_sessions_30d * 0.025
        - tenure_months * 0.006
        - (loyalty_tiers == "gold") * 0.38
        - (loyalty_tiers == "platinum") * 0.72
        + (profit_margin < 0.03) * 0.24
        + rng.normal(0, 0.45, n)
    )
    churn_probability_true = sigmoid(churn_logit)
    churned_next_90d = rng.binomial(1, churn_probability_true)

    customers = pd.DataFrame(
        {
            "customer_id": [f"CUST-{idx:05d}" for idx in range(1, n + 1)],
            "segment": segments,
            "region": regions,
            "primary_channel": channels,
            "loyalty_tier": loyalty_tiers,
            "tenure_months": tenure_months,
            "purchase_frequency_90d": purchase_frequency_90d.round(2),
            "avg_order_value": avg_order_value.round(2),
            "gross_revenue_12m": gross_revenue_12m.round(2),
            "discounts_12m": discounts_12m.round(2),
            "cogs_12m": cogs_12m.round(2),
            "returns_value_12m": returns_value_12m.round(2),
            "returns_rate": returns_rate.round(4),
            "complaint_count_90d": complaint_count_90d,
            "support_tickets_90d": support_tickets_90d,
            "service_cost_12m": service_cost_12m.round(2),
            "acquisition_cost_allocated": acquisition_cost_allocated.round(2),
            "email_open_rate": email_open_rate.round(4),
            "campaign_click_rate": campaign_click_rate.round(4),
            "app_sessions_30d": app_sessions_30d,
            "days_since_last_purchase": days_since_last_purchase.round(1),
            "nps_score": nps_score.round(1),
            "estimated_profit_12m": estimated_profit_12m.round(2),
            "profit_margin": profit_margin.round(4),
            "churned_next_90d": churned_next_90d.astype(int),
        }
    )
    return customers


def assign_customer_segments(frame: pd.DataFrame) -> pd.Series:
    high_value_cutoff = frame["estimated_profit_12m"].quantile(0.7)
    risk_cutoff = frame["churn_probability"].quantile(0.68) if "churn_probability" in frame else 0.45

    conditions = [
        (frame["estimated_profit_12m"] >= high_value_cutoff) & (frame.get("churn_probability", 0) >= risk_cutoff),
        (frame["estimated_profit_12m"] >= high_value_cutoff) & (frame.get("churn_probability", 0) < risk_cutoff),
        frame["estimated_profit_12m"] < 0,
    ]
    choices = ["high_value_at_risk", "high_value_loyal", "potentially_unprofitable"]
    return pd.Series(np.select(conditions, choices, default="low_value"), index=frame.index)

