from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.core.artifacts import ARTIFACT_ROOT, save_dataframe, save_json
from src.models.evaluation import regression_metrics, time_split

APPROVED_FORECAST_FEATURES = frozenset(
    {
        "lag_1",
        "lag_7",
        "rolling_mean_7",
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "week_of_year",
        "is_weekend",
    }
)


@dataclass
class ForecastResult:
    """Trained forecasting model, comparison metrics, and held-out predictions."""

    model: Pipeline
    metrics: dict[str, object]
    predictions: pd.DataFrame


def train_forecast_model(
    feature_frame: pd.DataFrame,
    *,
    date_column: str = "date",
    target_column: str = "revenue",
    feature_columns: Sequence[str] | None = None,
    train_fraction: float = 0.8,
) -> ForecastResult:
    """Train scaled Ridge on approved past-only features with a persistence baseline."""
    if date_column not in feature_frame.columns or target_column not in feature_frame.columns:
        raise ValueError("Forecast frame must contain date and target columns.")

    train, test = time_split(feature_frame, column=date_column, train_fraction=train_fraction)
    if feature_columns is None:
        derived_columns = [
            column for column in feature_frame.columns if column not in {date_column, target_column}
        ]
        unknown = [column for column in derived_columns if column not in APPROVED_FORECAST_FEATURES]
        if unknown:
            raise ValueError(f"Unapproved forecasting features: {', '.join(map(str, unknown))}")
        feature_columns = derived_columns
    feature_columns = list(feature_columns)
    if not feature_columns:
        raise ValueError("Forecast frame must contain at least one feature column.")
    missing = [column for column in feature_columns if column not in feature_frame.columns]
    if missing:
        raise ValueError(f"Missing forecasting features: {', '.join(missing)}")

    x_train = train[feature_columns].apply(pd.to_numeric, errors="coerce")
    x_test = test[feature_columns].apply(pd.to_numeric, errors="coerce")
    medians = x_train.median(numeric_only=True)
    x_train = x_train.fillna(medians).fillna(0)
    x_test = x_test.fillna(medians).fillna(0)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(random_state=42)),
        ]
    )
    model.fit(x_train, train[target_column])
    predictions = model.predict(x_test)

    if "lag_1" in test.columns:
        baseline = pd.to_numeric(test["lag_1"], errors="coerce").fillna(0)
        baseline_key = "baseline_persistence"
    else:
        baseline = pd.Series(train[target_column].median(), index=test.index)
        baseline_key = "baseline_train_median"

    metrics: dict[str, object] = {
        "model": regression_metrics(test[target_column], predictions),
        baseline_key: regression_metrics(test[target_column], baseline),
        "algorithm": "Ridge",
        "split_strategy": "chronological date-boundary",
        "horizon_days": 1,
        "feature_columns": feature_columns,
        "zero_target_rows": int((pd.to_numeric(test[target_column], errors="coerce") == 0).sum()),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_end": str(train[date_column].max()),
        "test_start": str(test[date_column].min()),
        "test_end": str(test[date_column].max()),
    }

    prediction_frame = test[[date_column, target_column]].copy()
    prediction_frame["model_prediction"] = predictions
    prediction_frame["baseline_prediction"] = baseline.to_numpy()
    return ForecastResult(
        model=model,
        metrics=metrics,
        predictions=prediction_frame.reset_index(drop=True),
    )


def save_forecast_artifacts(
    result: ForecastResult,
    *,
    name: str = "forecasting",
    root: Path = ARTIFACT_ROOT,
) -> dict[str, str]:
    """Write forecast metrics and held-out predictions locally."""
    return {
        "metrics": str(save_json(result.metrics, "metrics.json", subdirectory=name, root=root)),
        "predictions": str(
            save_dataframe(result.predictions, "predictions.csv", subdirectory=name, root=root)
        ),
    }
