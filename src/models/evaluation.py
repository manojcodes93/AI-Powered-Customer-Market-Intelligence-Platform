from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    y_score: Sequence[float],
) -> dict[str, float | None]:
    """Compute imbalance-aware classification metrics."""
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    scores = np.asarray(y_score, dtype=float)

    positive_rate = float(np.mean(actual == 1))
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "F1": float(f1_score(actual, predicted, zero_division=0)),
        "positive_rate": positive_rate,
        "PR-AUC_baseline": positive_rate,
        "ROC-AUC": None,
        "PR-AUC": None,
    }
    if len(np.unique(actual)) > 1:
        metrics["ROC-AUC"] = float(roc_auc_score(actual, scores))
        metrics["PR-AUC"] = float(average_precision_score(actual, scores))
    return metrics


def regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, and MAPE with explicit zero-row accounting."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    errors = actual - predicted

    non_zero = actual != 0
    zero_rows_excluded = int((~non_zero).sum())
    if non_zero.any():
        mape: float | None = float(
            np.mean(np.abs(errors[non_zero] / actual[non_zero])) * 100
        )
    elif np.allclose(predicted, 0):
        mape = 0.0
    else:
        mape = None

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "MAPE": mape,
        "MAPE_rows_used": int(non_zero.sum()),
        "zero_actual_rows_excluded": zero_rows_excluded,
    }


def time_split(
    frame: pd.DataFrame,
    *,
    column: str,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows chronologically using a time column."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    ordered = frame.sort_values(column).reset_index(drop=True)
    if ordered[column].isna().any():
        raise ValueError("Chronological split requires non-null time values.")
    unique_dates = ordered[column].drop_duplicates().tolist()
    if len(unique_dates) < 2:
        raise ValueError("Chronological split requires at least two distinct time values.")
    cutoff_index = int(len(unique_dates) * train_fraction)
    if cutoff_index == 0 or cutoff_index == len(unique_dates):
        raise ValueError("Not enough distinct time values for a chronological split.")
    cutoff = unique_dates[cutoff_index]
    return (
        ordered.loc[ordered[column] < cutoff].copy(),
        ordered.loc[ordered[column] >= cutoff].copy(),
    )
