CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    segment TEXT NOT NULL,
    region TEXT NOT NULL,
    primary_channel TEXT NOT NULL,
    loyalty_tier TEXT NOT NULL,
    tenure_months INTEGER NOT NULL
);

CREATE TABLE customer_financials (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    gross_revenue_12m NUMERIC(12, 2) NOT NULL,
    discounts_12m NUMERIC(12, 2) NOT NULL,
    cogs_12m NUMERIC(12, 2) NOT NULL,
    returns_value_12m NUMERIC(12, 2) NOT NULL,
    service_cost_12m NUMERIC(12, 2) NOT NULL,
    acquisition_cost_allocated NUMERIC(12, 2) NOT NULL,
    estimated_profit_12m NUMERIC(12, 2) NOT NULL,
    profit_margin NUMERIC(8, 4) NOT NULL
);

CREATE TABLE customer_engagement (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    purchase_frequency_90d NUMERIC(8, 2) NOT NULL,
    avg_order_value NUMERIC(10, 2) NOT NULL,
    email_open_rate NUMERIC(6, 4) NOT NULL,
    campaign_click_rate NUMERIC(6, 4) NOT NULL,
    app_sessions_30d INTEGER NOT NULL,
    days_since_last_purchase NUMERIC(8, 1) NOT NULL
);

CREATE TABLE customer_service_quality (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    returns_rate NUMERIC(6, 4) NOT NULL,
    complaint_count_90d INTEGER NOT NULL,
    support_tickets_90d INTEGER NOT NULL,
    nps_score NUMERIC(6, 1) NOT NULL
);

CREATE TABLE churn_scores (
    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
    scored_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    churn_probability NUMERIC(6, 4) NOT NULL,
    customer_value_segment TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    expected_intervention_value NUMERIC(12, 2) NOT NULL
);

