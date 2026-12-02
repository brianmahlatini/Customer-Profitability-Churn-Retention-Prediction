# Customer Profitability, Churn & Retention Prediction

> **📌 Portfolio version:** this project is a portfolio version of the kind of system I build for companies. Client data is confidential and can't be shared publicly, so it is built on non-confidential data that mirrors a real business scenario — the data used is described in this README.

A senior-level full-stack machine learning project that predicts customer churn risk, estimates customer profitability, segments customers by commercial value, explains key churn drivers, and ranks retention opportunities by expected financial value.

## Features

- Synthetic customer-level revenue, cost, purchase, returns, complaints, tenure, and engagement data generation
- Customer profitability estimate using revenue minus attributable costs
- Churn target: whether a customer leaves in the next 90 days
- Baseline model: Logistic Regression
- Stronger model: XGBoost Classifier when available
- Probability calibration, ROC-AUC, PR-AUC, recall, Brier score, and intervention-value evaluation
- Customer segmentation into high-value loyal, high-value at-risk, low-value, and potentially unprofitable groups
- SHAP-ready reason-code layer for churn drivers and retention actions
- FastAPI service for scores, metrics, segments, and retention queues
- React TypeScript dashboard for risk scores, profit, model quality, and prioritised retention work
- PostgreSQL schema and Power BI reporting notes

## Tech Stack

### Machine Learning

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- SHAP
- joblib

### Backend

- FastAPI
- Uvicorn
- pytest

### Frontend

- React
- TypeScript
- Vite
- Recharts
- Lucide React

### Database & Reporting

- PostgreSQL schema
- Power BI report design notes

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   └── ml/
│   │       ├── artifacts/
│   │       ├── data.py
│   │       ├── explain.py
│   │       ├── features.py
│   │       └── service.py
│   ├── scripts/
│   │   └── train_model.py
│   ├── tests/
│   │   ├── test_api.py
│   │   └── test_features.py
│   └── requirements.txt
├── database/
│   └── schema.sql
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── api.ts
│   │   ├── main.tsx
│   │   └── styles.css
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── reports/
│   └── powerbi_model_notes.md
├── .gitignore
└── README.md
```

## ML Design

### Dataset

The training script generates a deterministic customer dataset with:

- Customer profile: segment, region, primary channel, loyalty tier, tenure
- Revenue and cost: revenue, discounts, COGS, returns, service cost, allocated acquisition cost
- Purchase behavior: purchase frequency, average order value, recency
- Customer experience: complaints, support tickets, NPS, returns rate
- Engagement: email open rate, campaign click rate, app sessions

### Features X

The model uses customer-level commercial, behavioral, engagement, and service-quality features:

- Revenue and cost features
- Tenure and purchase frequency
- Returns, complaints, and support demand
- NPS and digital engagement
- Segment, region, channel, and loyalty tier

### Target y

`churned_next_90d = 1` when the customer churns during the next 90-day label window.

`churned_next_90d = 0` otherwise.

### Models Trained

- `LogisticRegression baseline`
- `XGBoost stronger_model`

Latest training run:

| Model | ROC AUC | PR-AUC | Precision | Recall | F1 | Brier | Threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression baseline | 0.6503 | 0.2572 | 0.2083 | 0.7627 | 0.3273 | 0.2220 | 0.3852 |
| XGBoost stronger_model | 0.6030 | 0.2241 | 0.1812 | 0.8814 | 0.3006 | 0.1287 | 0.1076 |

Selected runtime model: `LogisticRegression baseline`.

Financial evaluation for the top 15% highest-risk customers:

| Targeted Customers | Expected Value | Average Value Per Customer |
| ---: | ---: | ---: |
| 57 | 203.76 | 3.57 |

Artifacts are saved to:

```text
backend/app/ml/artifacts/churn_retention_model.joblib
backend/app/ml/artifacts/metrics.json
backend/app/ml/artifacts/scored_customers.json
backend/app/ml/artifacts/scored_customers.csv
```

## Local Setup

### 1. Backend

```bash
cd backend
python -m pip install -r requirements.txt
cd ..
python -m backend.scripts.train_model
uvicorn app.main:app --app-dir backend --reload
```

Backend API:

```text
http://localhost:8000/api/health
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend dashboard:

```text
http://localhost:5173
```

## API Endpoints

- `GET /api/health`
- `GET /api/customers`
- `GET /api/segments`
- `GET /api/ml/features`
- `GET /api/ml/metrics`
- `GET /api/customer-risk/{customer_id}`
- `GET /api/retention/opportunities?limit=25`

The retention response includes:

- Customer profile
- Churn probability
- Estimated profit
- Profit segment
- Recommended retention action
- Expected intervention value

## Retraining

Run:

```bash
python -m backend.scripts.train_model
```

This regenerates:

- Synthetic customer dataset
- Feature matrix
- Logistic Regression baseline
- XGBoost stronger model
- Model comparison metrics
- Calibration bins
- Financial value estimate
- Saved model artifacts

## Testing

```bash
pytest backend/tests
```

## Repository

- Owner: `brianmahlatini`
- Repository: `Customer-Profitability-Churn-Retention-Prediction`

