import pandas as pd
import pytest

from src.domains.ecommerce.features import build_forecast_features
from src.models.forecasting import save_forecast_artifacts, train_forecast_model


def feature_frame():
    revenue = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "revenue": [100 + (index % 7) * 10 + index * 0.5 for index in range(60)],
        }
    )
    return build_forecast_features(revenue, lags=(1, 7), rolling_windows=(7,))


def test_train_forecast_model_uses_chronological_split():
    result = train_forecast_model(feature_frame())

    assert result.metrics["split_strategy"] == "chronological date-boundary"
    assert result.metrics["horizon_days"] == 1
    assert result.metrics["train_rows"] + result.metrics["test_rows"] == len(feature_frame())
    assert result.metrics["train_end"] < result.metrics["test_start"]
    assert "model" in result.metrics
    assert "baseline_persistence" in result.metrics
    assert len(result.predictions) == result.metrics["test_rows"]


def test_train_forecast_model_requires_target_column():
    frame = feature_frame().drop(columns="revenue")

    with pytest.raises(ValueError, match="date and target columns"):
        train_forecast_model(frame)


def test_train_forecast_model_rejects_unapproved_features():
    frame = feature_frame().assign(future_leakage=lambda data: data["revenue"])

    with pytest.raises(ValueError, match="Unapproved forecasting features"):
        train_forecast_model(frame)


def test_save_forecast_artifacts(tmp_path):
    result = train_forecast_model(feature_frame())

    paths = save_forecast_artifacts(result, name="test_forecasting", root=tmp_path)

    assert (tmp_path / "test_forecasting" / "metrics.json").exists()
    assert (tmp_path / "test_forecasting" / "predictions.csv").exists()
    assert len(paths) == 2
