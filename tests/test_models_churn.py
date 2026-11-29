import pandas as pd
import pytest

from src.models.churn import save_churn_artifacts, train_churn_model

FEATURES = (
    "recency_days",
    "frequency_orders",
    "monetary_value",
    "average_order_value",
    "tenure_days",
)


def churn_dataset():
    snapshots = pd.to_datetime(["2024-01-01", "2024-04-01", "2024-07-01"])
    rows = []
    for snapshot_index, snapshot in enumerate(snapshots):
        for customer_index in range(6):
            churn = customer_index % 3 == 0
            rows.append(
                {
                    "customer_unique_id": f"u{snapshot_index}_{customer_index}",
                    "snapshot_date": snapshot,
                    "recency_days": 10 + customer_index * 3,
                    "frequency_orders": 1 + customer_index,
                    "monetary_value": 50.0 + customer_index * 25,
                    "average_order_value": 25.0 + customer_index * 10,
                    "tenure_days": 30 + customer_index * 5,
                    "churn_label": int(churn),
                }
            )
    return pd.DataFrame(rows)


def test_train_churn_model_uses_snapshot_based_split():
    result = train_churn_model(churn_dataset(), feature_columns=FEATURES)

    assert result.metrics["split_strategy"] == "snapshot-based time split"
    assert result.metrics["test_snapshots"] == ["2024-07-01 00:00:00"]
    assert result.metrics["train_rows"] == 12
    assert result.metrics["test_rows"] == 6
    assert "ROC-AUC" in result.metrics
    assert len(result.predictions) == 6


def test_train_churn_model_requires_two_snapshots():
    dataset = churn_dataset()
    dataset = dataset.loc[dataset["snapshot_date"] == dataset["snapshot_date"].min()]

    with pytest.raises(ValueError, match="at least two snapshot dates"):
        train_churn_model(dataset, feature_columns=FEATURES)


def test_train_churn_model_rejects_missing_columns():
    dataset = churn_dataset().drop(columns="monetary_value")

    with pytest.raises(ValueError, match="Missing churn columns"):
        train_churn_model(dataset, feature_columns=FEATURES)


def test_train_churn_model_rejects_overlapping_validation_windows():
    dataset = churn_dataset()
    dataset["prediction_window_end"] = dataset["snapshot_date"] + pd.Timedelta(days=270)

    with pytest.raises(ValueError, match="overlap"):
        train_churn_model(dataset, feature_columns=FEATURES)


def test_save_churn_artifacts(tmp_path):
    result = train_churn_model(churn_dataset(), feature_columns=FEATURES)

    paths = save_churn_artifacts(result, name="test_churn", root=tmp_path)

    assert (tmp_path / "test_churn" / "metrics.json").exists()
    assert (tmp_path / "test_churn" / "predictions.csv").exists()
    assert len(paths) == 2
