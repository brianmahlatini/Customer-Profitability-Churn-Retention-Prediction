from fastapi.testclient import TestClient

from backend.scripts.train_model import main as train_model


def test_health_endpoint_after_training() -> None:
    train_model()
    from backend.app.main import app

    client = TestClient(app)
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_retention_opportunities_endpoint_returns_ranked_customers() -> None:
    train_model()
    from backend.app.main import app

    client = TestClient(app)
    response = client.get("/api/retention/opportunities?limit=5")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) <= 5
    assert {"customer_id", "churn_probability", "estimated_profit_12m", "recommended_action"}.issubset(payload[0])

