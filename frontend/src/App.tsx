import { useEffect, useMemo, useState } from "react";
import { Activity, BadgeDollarSign, CircleDollarSign, ShieldAlert, Target } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { getMetrics, getOpportunities, Metrics, Opportunity } from "./api";

const money = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });

function Stat({ label, value, icon: Icon }: { label: string; value: string; icon: typeof Activity }) {
  return (
    <section className="stat">
      <div className="statIcon">
        <Icon size={20} />
      </div>
      <span>{label}</span>
      <strong>{value}</strong>
    </section>
  );
}

function segmentLabel(value: string) {
  return value.replaceAll("_", " ");
}

export function App() {
  const [opportunities, setOpportunities] = useState<Opportunity[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);

  useEffect(() => {
    getOpportunities().then(setOpportunities);
    getMetrics().then(setMetrics);
  }, []);

  const chartData = useMemo(
    () =>
      opportunities.slice(0, 10).map((item) => ({
        customer: item.customer_id.replace("CUST-", ""),
        risk: Math.round(item.churn_probability * 100),
        value: Math.max(0, Math.round(item.expected_intervention_value))
      })),
    [opportunities]
  );

  const topValue = opportunities.reduce((sum, item) => sum + Math.max(0, item.expected_intervention_value), 0);

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Customer Profitability, Churn & Retention Prediction</p>
          <h1>Retention Command Center</h1>
        </div>
        <div className="modelBadge">
          <Target size={18} />
          <span>{metrics?.selected_model ?? "Training artifact pending"}</span>
        </div>
      </header>

      <section className="statsGrid">
        <Stat label="Customers scored" value={(metrics?.dataset.customers ?? opportunities.length).toLocaleString()} icon={Activity} />
        <Stat label="Portfolio profit" value={money.format(metrics?.dataset.total_estimated_profit ?? 0)} icon={CircleDollarSign} />
        <Stat label="Churn rate" value={percent.format(metrics?.dataset.churn_rate ?? 0)} icon={ShieldAlert} />
        <Stat label="Top queue value" value={money.format(topValue)} icon={BadgeDollarSign} />
      </section>

      <section className="workArea">
        <div className="chartPane">
          <div className="sectionHeader">
            <h2>Highest Priority Accounts</h2>
            <span>{opportunities.length} ranked opportunities</span>
          </div>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="customer" tickLine={false} axisLine={false} />
              <YAxis tickLine={false} axisLine={false} />
              <Tooltip />
              <Bar dataKey="risk" name="Churn risk %" fill="#d64f4f" radius={[5, 5, 0, 0]} />
              <Bar dataKey="value" name="Intervention value" fill="#2f7f6f" radius={[5, 5, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="modelPane">
          <div className="sectionHeader">
            <h2>Model Evaluation</h2>
            <span>{metrics?.target ?? "churned_next_90d"}</span>
          </div>
          <div className="metricRows">
            {(metrics?.model_comparison ?? []).map((model) => (
              <div className="metricRow" key={String(model.model)}>
                <strong>{model.model}</strong>
                <span>ROC {Number(model.roc_auc).toFixed(3)}</span>
                <span>PR {Number(model.pr_auc).toFixed(3)}</span>
                <span>Recall {Number(model.recall).toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="queue">
        <div className="sectionHeader">
          <h2>Retention Action Queue</h2>
          <span>Sorted by expected financial value</span>
        </div>
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>Customer</th>
                <th>Segment</th>
                <th>Risk</th>
                <th>Profit</th>
                <th>Value</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {opportunities.map((item) => (
                <tr key={item.customer_id}>
                  <td>
                    <strong>{item.customer_id}</strong>
                    <span>{item.region} / {item.loyalty_tier}</span>
                  </td>
                  <td>{segmentLabel(item.customer_value_segment)}</td>
                  <td>{percent.format(item.churn_probability)}</td>
                  <td>{money.format(item.estimated_profit_12m)}</td>
                  <td>{money.format(item.expected_intervention_value)}</td>
                  <td>{item.recommended_action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}

