from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.core.artifacts import ARTIFACT_ROOT, save_dataframe, save_json
from src.models.evaluation import classification_metrics


@dataclass
class ChurnResult:
    """Trained churn model, metrics, and held-out predictions."""

    model: Pipeline
    metrics: dict[str, object]
    predictions: pd.DataFrame
    feature_columns: tuple[str, ...]


def _split_by_snapshot(
    frame: pd.DataFrame,
    *,
    column: str,
    train_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(frame[column].dropna().unique())
    if len(dates) < 2:
        raise ValueError("Churn validation requires at least two snapshot dates.")
    split_index = int(len(dates) * train_fraction)
    if split_index == 0 or split_index == len(dates):
        raise ValueError("Not enough snapshot dates for a time-based split.")
    train_dates = dates[:split_index]
    test_dates = dates[split_index:]
    return (
        frame.loc[frame[column].isin(train_dates)].copy(),
        frame.loc[frame[column].isin(test_dates)].copy(),
    )


def train_churn_model(
    dataset: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    target_column: str = "churn_label",
    time_column: str = "snapshot_date",
    id_column: str = "customer_unique_id",
    train_fraction: float = 0.7,
    random_state: int = 42,
) -> ChurnResult:
    """Train a class-weighted logistic baseline with snapshot-based validation."""
    required = {target_column, time_column, id_column, *feature_columns}
    missing = [column for column in required if column not in dataset.columns]
    if missing:
        raise ValueError(f"Missing churn columns: {', '.join(missing)}")

    train, test = _split_by_snapshot(
        dataset,
        column=time_column,
        train_fraction=train_fraction,
    )
    if "prediction_window_end" in dataset.columns:
        train_window_end = pd.to_datetime(train["prediction_window_end"]).max()
        test_snapshot_start = pd.to_datetime(test[time_column]).min()
        if train_window_end > test_snapshot_start:
            raise ValueError(
                "Churn validation windows overlap: training labels extend into the test period."
            )
    x_train = train[list(feature_columns)].apply(pd.to_numeric, errors="coerce")
    x_test = test[list(feature_columns)].apply(pd.to_numeric, errors="coerce")
    medians = x_train.median(numeric_only=True)
    x_train = x_train.fillna(medians).fillna(0)
    x_test = x_test.fillna(medians).fillna(0)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, train[target_column].astype(int))

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics: dict[str, object] = classification_metrics(
        test[target_column].astype(int),
        predictions,
        probabilities,
    )
    metrics.update(
        {
            "algorithm": "LogisticRegression",
            "split_strategy": "snapshot-based time split",
            "train_snapshots": sorted(str(value) for value in train[time_column].unique()),
            "test_snapshots": sorted(str(value) for value in test[time_column].unique()),
            "feature_columns": list(feature_columns),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_max_prediction_window_end": (
                str(pd.to_datetime(train["prediction_window_end"]).max())
                if "prediction_window_end" in train.columns
                else None
            ),
            "test_first_snapshot": str(pd.to_datetime(test[time_column]).min()),
            "train_test_customers_overlap": (
                len(
                    set(train[id_column].dropna())
                    & set(test[id_column].dropna())
                )
                if id_column in train.columns and id_column in test.columns
                else None
            ),
        }
    )

    prediction_frame = test[[id_column, time_column, target_column]].copy()
    prediction_frame["prediction"] = predictions
    prediction_frame["churn_probability"] = probabilities
    return ChurnResult(
        model=model,
        metrics=metrics,
        predictions=prediction_frame.reset_index(drop=True),
        feature_columns=tuple(feature_columns),
    )


def save_churn_artifacts(
    result: ChurnResult,
    *,
    name: str = "churn",
    root: Path = ARTIFACT_ROOT,
) -> dict[str, str]:
    """Write churn metrics and held-out predictions locally."""
    return {
        "metrics": str(save_json(result.metrics, "metrics.json", subdirectory=name, root=root)),
        "predictions": str(
            save_dataframe(result.predictions, "predictions.csv", subdirectory=name, root=root)
        ),
    }
