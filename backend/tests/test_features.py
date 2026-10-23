from backend.app.ml.data import DataConfig, assign_customer_segments, generate_customer_dataset
from backend.app.ml.features import MODEL_FEATURES, TARGET


def test_generated_dataset_has_model_features_and_target() -> None:
    frame = generate_customer_dataset(DataConfig(customers=80, seed=7))

    assert set(MODEL_FEATURES).issubset(frame.columns)
    assert TARGET in frame.columns
    assert frame["customer_id"].is_unique
    assert frame[TARGET].isin([0, 1]).all()


def test_segment_assignment_returns_expected_labels() -> None:
    frame = generate_customer_dataset(DataConfig(customers=80, seed=7))
    frame["churn_probability"] = 0.4

    labels = set(assign_customer_segments(frame))

    assert labels.issubset({"high_value_at_risk", "high_value_loyal", "low_value", "potentially_unprofitable"})

