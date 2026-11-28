import pandas as pd
import pytest

from src.models.segmentation import fit_segmentation, save_segmentation_artifacts


def feature_frame():
    return pd.DataFrame(
        {
            "customer_unique_id": [f"u{index}" for index in range(12)],
            "recency_days": [1, 2, 3, 4] * 3,
            "frequency_orders": [10, 1, 5, 2] * 3,
            "monetary_value": [1000, 50, 300, 120] * 3,
        }
    )


def test_fit_segmentation_creates_labels_metrics_and_summary():
    result = fit_segmentation(
        feature_frame(),
        feature_columns=("recency_days", "frequency_orders", "monetary_value"),
        customer_column="customer_unique_id",
        n_clusters=3,
    )

    assert len(result.labels) == 12
    assert result.labels["cluster"].nunique() == 3
    assert result.metrics["algorithm"] == "KMeans"
    assert sum(result.metrics["cluster_sizes"].values()) == 12
    assert result.cluster_summary["customer_count"].sum() == 12


def test_fit_segmentation_accepts_missing_values():
    frame = feature_frame()
    frame.loc[0, "monetary_value"] = None

    result = fit_segmentation(
        frame,
        feature_columns=("recency_days", "frequency_orders", "monetary_value"),
        n_clusters=2,
    )

    assert len(result.labels) == 12


def test_fit_segmentation_rejects_missing_feature_columns():
    with pytest.raises(ValueError, match="Missing feature columns"):
        fit_segmentation(feature_frame(), feature_columns=("missing",), n_clusters=2)


def test_save_segmentation_artifacts(tmp_path):
    result = fit_segmentation(
        feature_frame(),
        feature_columns=("recency_days", "frequency_orders", "monetary_value"),
        n_clusters=2,
    )

    paths = save_segmentation_artifacts(result, name="test_segmentation", root=tmp_path)

    assert all(path.endswith((".json", ".csv")) for path in paths.values())
    assert (tmp_path / "test_segmentation" / "metrics.json").exists()
