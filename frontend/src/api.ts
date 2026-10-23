export type Opportunity = {
  customer_id: string;
  segment: string;
  region: string;
  loyalty_tier: string;
  gross_revenue_12m: number;
  estimated_profit_12m: number;
  profit_margin: number;
  churn_probability: number;
  customer_value_segment: string;
  recommended_action: string;
  expected_intervention_value: number;
};

export type Metrics = {
  selected_model: string;
  target: string;
  model_comparison: Array<Record<string, number | string>>;
  financial_value_at_top_15_percent: Record<string, number>;
  dataset: Record<string, number>;
};

const fallbackOpportunities: Opportunity[] = [
  {
    customer_id: "CUST-00042",
    segment: "enterprise",
    region: "west",
    loyalty_tier: "gold",
    gross_revenue_12m: 18942,
    estimated_profit_12m: 6420,
    profit_margin: 0.339,
    churn_probability: 0.71,
    customer_value_segment: "high_value_at_risk",
    recommended_action: "Prioritise service recovery with a senior support callback and issue-specific credit.",
    expected_intervention_value: 803.3
  }
];

export async function fetchJson<T>(path: string, fallback: T): Promise<T> {
  try {
    const response = await fetch(path);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    return (await response.json()) as T;
  } catch {
    return fallback;
  }
}

export function getOpportunities() {
  return fetchJson<Opportunity[]>("/api/retention/opportunities?limit=30", fallbackOpportunities);
}

export function getMetrics() {
  return fetchJson<Metrics>("/api/ml/metrics", {
    selected_model: "XGBoost stronger_model",
    target: "churned_next_90d",
    model_comparison: [],
    financial_value_at_top_15_percent: {
      targeted_customers: 0,
      expected_value: 0,
      avg_value_per_customer: 0
    },
    dataset: {
      customers: 0,
      churn_rate: 0,
      profitable_customer_rate: 0,
      total_estimated_profit: 0
    }
  });
}

