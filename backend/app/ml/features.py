from __future__ import annotations

from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "churned_next_90d"
ID_COLUMNS = ["customer_id"]
CATEGORICAL_FEATURES = ["segment", "region", "primary_channel", "loyalty_tier"]
NUMERIC_FEATURES = [
    "tenure_months",
    "purchase_frequency_90d",
    "avg_order_value",
    "gross_revenue_12m",
    "discounts_12m",
    "cogs_12m",
    "returns_value_12m",
    "returns_rate",
    "complaint_count_90d",
    "support_tickets_90d",
    "service_cost_12m",
    "acquisition_cost_allocated",
    "email_open_rate",
    "campaign_click_rate",
    "app_sessions_30d",
    "days_since_last_purchase",
    "nps_score",
    "estimated_profit_12m",
    "profit_margin",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


@dataclass(frozen=True)
class FeatureCatalog:
    revenue_and_cost: list[str]
    behavior: list[str]
    engagement: list[str]
    service_quality: list[str]
    customer_profile: list[str]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def feature_catalog() -> dict[str, list[str]]:
    return FeatureCatalog(
        revenue_and_cost=[
            "gross_revenue_12m",
            "discounts_12m",
            "cogs_12m",
            "returns_value_12m",
            "service_cost_12m",
            "acquisition_cost_allocated",
            "estimated_profit_12m",
            "profit_margin",
        ],
        behavior=[
            "purchase_frequency_90d",
            "avg_order_value",
            "days_since_last_purchase",
            "returns_rate",
        ],
        engagement=["email_open_rate", "campaign_click_rate", "app_sessions_30d"],
        service_quality=["complaint_count_90d", "support_tickets_90d", "nps_score"],
        customer_profile=["segment", "region", "primary_channel", "loyalty_tier", "tenure_months"],
    ).__dict__

