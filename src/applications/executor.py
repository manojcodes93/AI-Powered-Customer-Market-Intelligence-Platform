from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.roles import ConfirmedRoles

from .catalogue import get_application
from .compatibility import score_compatibility
from .contracts import (
    ApplicationApproval,
    ApplicationCategory,
    ApplicationSpec,
    ApplicationStatus,
    CompatibilityResult,
    ExecutionResult,
    ExecutionStatus,
)


class ApplicationBlocked(RuntimeError):
    """Raised when data shape prevents a predefined application from running."""


def _plain(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray, pd.Series, pd.Index)):
        return [_plain(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return [
            [_plain(item) for item in row]
            for row in value.itertuples(index=False, name=None)
        ]
    return str(value)


def _safe_float(value: Any) -> float | None:
    converted = _plain(value)
    if isinstance(converted, bool) or not isinstance(converted, (int, float)):
        return None
    return float(converted)


def _result(
    application_id: str,
    status: ExecutionStatus,
    metrics: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    messages: list[str] | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        application_id=application_id,
        status=status,
        metrics=_plain(metrics or {}),
        artifacts=_plain(artifacts or {}),
        messages=[str(message) for message in messages or []],
    )


def _series(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    for column in frame.columns:
        if str(column) == name:
            return frame[column]
    raise KeyError(name)


def _column_names(frame: pd.DataFrame) -> list[str]:
    return [str(column) for column in frame.columns]


def _select(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({name: _series(frame, name) for name in names}, index=frame.index)


def _is_numeric_like(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return True
    sample = series.dropna().astype(str).head(200)
    sample = sample[sample.str.strip().ne("")]
    if sample.empty:
        return False
    return float(pd.to_numeric(sample, errors="coerce").notna().mean()) >= 0.9


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [
        name
        for name in _column_names(frame)
        if _is_numeric_like(_series(frame, name))
    ]


def _categorical_columns(frame: pd.DataFrame) -> list[str]:
    return [
        name
        for name in _column_names(frame)
        if not _is_numeric_like(_series(frame, name))
        and _parse_datetime(_series(frame, name)) is None
    ]


def _numeric_values(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def _parse_datetime(series: pd.Series) -> pd.Series | None:
    if pd.api.types.is_bool_dtype(series) or _is_numeric_like(series):
        return None
    non_null = series.dropna()
    if non_null.empty:
        return None
    try:
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        try:
            parsed = pd.to_datetime(non_null, errors="coerce")
        except (TypeError, ValueError, OverflowError):
            return None
    if float(parsed.notna().mean()) < 0.8:
        return None
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        return pd.to_datetime(series, errors="coerce")


def _resolve_datetime_column(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[str, pd.Series] | None:
    columns = _column_names(frame)
    if roles is not None and roles.datetime_column is not None:
        name = str(roles.datetime_column)
        if name in columns:
            parsed = _parse_datetime(_series(frame, name))
            if parsed is not None:
                return name, parsed
    hints = ("date", "time", "timestamp", "created", "updated")
    for name in columns:
        if not any(hint in name.lower() for hint in hints):
            continue
        parsed = _parse_datetime(_series(frame, name))
        if parsed is not None:
            return name, parsed
    for name in columns:
        parsed = _parse_datetime(_series(frame, name))
        if parsed is not None:
            return name, parsed
    return None


def _numeric_summary(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for name in _numeric_columns(frame):
        values = _numeric_values(_series(frame, name)).dropna()
        summary[name] = {
            "count": int(values.size),
            "null_count": int(len(frame) - values.size),
            "mean": _safe_float(values.mean()),
            "std": _safe_float(values.std()),
            "min": _safe_float(values.min()),
            "q25": _safe_float(values.quantile(0.25)),
            "median": _safe_float(values.median()),
            "q75": _safe_float(values.quantile(0.75)),
            "max": _safe_float(values.max()),
        }
    return summary


def _categorical_summary(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for name in _categorical_columns(frame):
        series = _series(frame, name)
        non_null = int(series.notna().sum())
        unique_count = int(series.nunique(dropna=True))
        summary[name] = {
            "non_null_count": non_null,
            "null_count": int(series.isna().sum()),
            "unique_count": unique_count,
            "duplicate_values": max(non_null - unique_count, 0),
        }
    return summary


def _correlation_parts(
    frame: pd.DataFrame,
) -> tuple[list[str], list[list[float | None]], list[dict[str, Any]]]:
    columns = _numeric_columns(frame)
    data = pd.DataFrame(
        {name: _numeric_values(_series(frame, name)) for name in columns},
        index=frame.index,
    )
    if len(columns) < 2:
        return columns, [], []
    matrix = data.corr(method="pearson").reindex(index=columns, columns=columns)
    values: list[list[float | None]] = [
        [_safe_float(item) for item in row]
        for row in matrix.to_numpy()
    ]
    pairs: list[dict[str, Any]] = []
    for first_index in range(len(columns)):
        for second_index in range(first_index + 1, len(columns)):
            correlation = _safe_float(
                matrix.iloc[first_index, second_index]
            )
            pairs.append(
                {
                    "column_a": columns[first_index],
                    "column_b": columns[second_index],
                    "pearson_r": correlation,
                    "absolute_pearson_r": (
                        abs(correlation) if correlation is not None else None
                    ),
                }
            )
    return columns, values, pairs


def _quality_application(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = len(frame)
    columns = len(frame.columns)
    total_cells = max(rows * columns, 1)
    missing_cells = int(frame.isna().sum().sum())
    missing_pct = missing_cells / total_cells
    duplicate_rows = int(frame.duplicated().sum())
    duplicate_pct = duplicate_rows / rows if rows else 0.0
    quality_score = round(
        max(0.0, min(100.0, (0.7 * (1 - missing_pct) + 0.3 * (1 - duplicate_pct)) * 100)),
        2,
    )
    column_quality: dict[str, dict[str, Any]] = {}
    for name in _column_names(frame):
        series = _series(frame, name)
        column_missing = int(series.isna().sum())
        column_quality[name] = {
            "missing_count": column_missing,
            "missing_pct": round(column_missing / rows if rows else 0.0, 6),
            "unique_count": int(series.nunique(dropna=True)),
        }
    issues: list[str] = []
    if missing_pct >= 0.3:
        issues.append(f"{missing_pct:.1%} of cells are missing")
    if duplicate_rows:
        issues.append(f"{duplicate_rows} duplicate rows were detected")
    metrics = {
        "row_count": rows,
        "column_count": columns,
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 6),
        "duplicate_rows": duplicate_rows,
        "quality_score": quality_score,
    }
    artifacts = {
        "summary": metrics,
        "columns": column_quality,
        "issues": issues,
    }
    return metrics, artifacts


def _statistical_application(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    numeric = _numeric_summary(frame)
    categorical = _categorical_summary(frame)
    metrics = {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "numeric_columns_summarized": len(numeric),
        "categorical_columns_summarized": len(categorical),
    }
    artifacts = {"numeric": numeric, "categorical": categorical}
    return metrics, artifacts


def _correlation_application(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    columns, matrix, pairs = _correlation_parts(frame)
    strong = [pair for pair in pairs if (pair["absolute_pearson_r"] or 0.0) >= 0.6]
    correlations = [
        abs(pair["pearson_r"])
        for pair in pairs
        if pair["pearson_r"] is not None
    ]
    metrics = {
        "pair_count": len(pairs),
        "strong_correlations": len(strong),
        "average_abs_correlation": (
            round(float(sum(correlations) / len(correlations)), 6)
            if correlations
            else None
        ),
    }
    artifacts = {
        "columns": columns,
        "matrix": matrix,
        "pairs": pairs,
        "strong_pairs": strong,
    }
    return metrics, artifacts


def _univariate_application(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    numeric = _numeric_summary(frame)
    categorical = _categorical_summary(frame)
    metrics = {
        "numeric_columns_summarized": len(numeric),
        "categorical_columns_summarized": len(categorical),
    }
    artifacts = {"numeric": numeric, "categorical": categorical}
    return metrics, artifacts


def _bivariate_application(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    columns, matrix, pairs = _correlation_parts(frame)
    strong = [pair for pair in pairs if (pair["absolute_pearson_r"] or 0.0) >= 0.6]
    metrics = {
        "numeric_pair_count": len(pairs),
        "strong_relationships": len(strong),
    }
    artifacts = {
        "columns": columns,
        "matrix": matrix,
        "relationships": pairs,
    }
    return metrics, artifacts


def _trend_application(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = _resolve_datetime_column(frame, roles)
    if resolved is None:
        raise ApplicationBlocked("No parseable datetime column is available for trend analysis")
    datetime_column, parsed = resolved
    trends: dict[str, dict[str, Any]] = {}
    for name in _numeric_columns(frame):
        valid = pd.DataFrame(
            {"time": parsed, "value": _numeric_values(_series(frame, name))}
        ).dropna()
        if len(valid) < 2:
            continue
        valid = valid.sort_values("time", kind="mergesort")
        split_index = max(1, len(valid) // 2)
        first = valid["value"].iloc[:split_index]
        second = valid["value"].iloc[split_index:]
        if first.empty or second.empty:
            continue
        first_mean = _safe_float(first.mean())
        second_mean = _safe_float(second.mean())
        if first_mean is None or second_mean is None:
            continue
        change = second_mean - first_mean
        if abs(change) < 1e-12:
            direction = "stable"
        elif change > 0:
            direction = "increasing"
        else:
            direction = "decreasing"
        percent_change = (
            change / first_mean * 100.0 if abs(first_mean) > 1e-12 else None
        )
        trends[f"{datetime_column}:{name}"] = {
            "datetime_column": datetime_column,
            "value_column": name,
            "row_count": int(len(valid)),
            "first_half_mean": first_mean,
            "second_half_mean": second_mean,
            "absolute_change": change,
            "percent_change": percent_change,
            "direction": direction,
        }
    metrics = {
        "trend_count": len(trends),
        "increasing_trends": sum(
            1 for trend in trends.values() if trend["direction"] == "increasing"
        ),
        "decreasing_trends": sum(
            1 for trend in trends.values() if trend["direction"] == "decreasing"
        ),
    }
    artifacts = {"datetime_column": datetime_column, "trends": trends}
    return metrics, artifacts


def _outlier_application(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    columns = _numeric_columns(frame)
    details: dict[str, dict[str, Any]] = {}
    total = 0
    for name in columns:
        values = _numeric_values(_series(frame, name)).dropna()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            lower = None
            upper = None
            count = 0
        else:
            lower = float(q1 - 1.5 * iqr)
            upper = float(q3 + 1.5 * iqr)
            count = int(((values < lower) | (values > upper)).sum())
        total += count
        details[name] = {
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_pct": round(count / len(values) if len(values) else 0.0, 6),
        }
    metrics = {
        "numeric_columns_checked": len(columns),
        "outlier_count": total,
    }
    artifacts = {"columns": details}
    return metrics, artifacts


def _run_automatic(
    spec: ApplicationSpec,
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    if spec.id == "data_quality_report":
        metrics, artifacts = _quality_application(frame)
    elif spec.id == "statistical_summary":
        metrics, artifacts = _statistical_application(frame)
    elif spec.id == "correlation_analysis":
        metrics, artifacts = _correlation_application(frame)
    elif spec.id == "univariate_eda":
        metrics, artifacts = _univariate_application(frame)
    elif spec.id == "bivariate_eda":
        metrics, artifacts = _bivariate_application(frame)
    elif spec.id == "trend_analysis":
        metrics, artifacts = _trend_application(frame, roles)
    elif spec.id == "outlier_detection":
        metrics, artifacts = _outlier_application(frame)
    else:
        raise ValueError(f"No automatic implementation for {spec.id}")
    return metrics, artifacts, ["Aggregate-only outputs; no raw rows were included."]


def _feature_frame(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    *,
    numeric_only: bool = False,
) -> pd.DataFrame:
    if roles is None or not roles.features:
        raise ValueError("Confirmed feature columns are required")
    names = [str(name) for name in roles.features]
    if roles.target is not None and str(roles.target) in names:
        names = [name for name in names if name != str(roles.target)]
    if numeric_only:
        names = [name for name in names if _is_numeric_like(_series(frame, name))]
    if not names:
        raise ValueError("No usable confirmed feature columns are available")
    return _select(frame, names)


def _target_series(frame: pd.DataFrame, roles: ConfirmedRoles | None) -> pd.Series:
    if roles is None or roles.target is None:
        raise ValueError("A confirmed target column is required")
    return _series(frame, str(roles.target))


def _tabular_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = [
        name for name in features.columns if _is_numeric_like(features[name])
    ]
    categorical = [name for name in features.columns if name not in numeric]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="missing"),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("No usable feature columns were confirmed")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    classes: list[Any],
    scores: np.ndarray | None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }
    if len(classes) == 2:
        positive = classes[1]
        binary_true = (y_true == positive).astype(int)
        if scores is not None and binary_true.nunique() == 2:
            metrics["pr_auc"] = float(
                average_precision_score(binary_true, np.asarray(scores)[:, 1])
            )
        else:
            metrics["pr_auc"] = None
        metrics["majority_class_baseline"] = float(
            y_true.value_counts(normalize=True).max()
        )
    return metrics


def _run_classification(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles)
    target = _target_series(frame, roles)
    valid = target.notna()
    features = features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].reset_index(drop=True)
    if target.nunique() < 2:
        raise ValueError("Classification requires at least two target classes")
    counts = target.value_counts()
    stratify = target if int(counts.min()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )
    if y_train.nunique() < 2:
        raise ValueError("The training split contains fewer than two target classes")
    pipeline = Pipeline(
        [
            ("preprocess", _tabular_preprocessor(features)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    classes = list(pipeline.named_steps["model"].classes_)
    scores = pipeline.predict_proba(x_test) if len(classes) == 2 else None
    metrics = _classification_metrics(y_test, predictions, classes, scores)
    matrix = confusion_matrix(y_test, predictions, labels=classes)
    artifacts = {
        "classes": [str(label) for label in classes],
        "confusion_matrix": [[int(value) for value in row] for row in matrix],
        "split_counts": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "total_rows": int(len(features)),
        },
        "class_counts": {
            str(label): int(count) for label, count in counts.items()
        },
    }
    return metrics, artifacts, []


def _run_regression(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles)
    target = pd.to_numeric(_target_series(frame, roles), errors="coerce")
    valid = target.notna()
    features = features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].astype(float).reset_index(drop=True)
    if target.empty:
        raise ValueError("Regression requires a numeric target with valid values")
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42
    )
    pipeline = Pipeline(
        [
            ("preprocess", _tabular_preprocessor(features)),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    actual = y_test.to_numpy(dtype=float)
    baseline = np.full(len(actual), float(y_train.mean()))
    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": rmse,
        "r2": float(r2_score(actual, predictions)),
        "mean_baseline_mae": float(mean_absolute_error(actual, baseline)),
    }
    artifacts = {
        "split_counts": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "total_rows": int(len(features)),
        },
        "model": "linear_regression",
    }
    return metrics, artifacts, []


def _run_segmentation(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles, numeric_only=True)
    n_clusters = int(params.get("n_clusters", 3))
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1")
    if n_clusters > len(features):
        raise ValueError("n_clusters cannot exceed the number of rows")
    prepared = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    ).fit_transform(features)
    if prepared.shape[1] < 1:
        raise ValueError("No numeric feature values are available")
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(prepared)
    metrics: dict[str, Any] = {"inertia": float(model.inertia_)}
    if 2 <= n_clusters <= len(features) - 1 and len(set(labels.tolist())) > 1:
        metrics["silhouette_score"] = float(silhouette_score(prepared, labels))
    artifacts = {
        "cluster_sizes": {
            str(int(label)): int(count)
            for label, count in pd.Series(labels).value_counts().sort_index().items()
        },
        "cluster_centers": [
            [_safe_float(value) for value in center] for center in model.cluster_centers_
        ],
        "n_clusters": n_clusters,
    }
    return metrics, artifacts, ["Cluster assignments require business interpretation."]


def _run_anomaly(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles, numeric_only=True)
    contamination = float(params.get("contamination", 0.05))
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5")
    prepared = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    ).fit_transform(features)
    if prepared.shape[1] < 1:
        raise ValueError("No numeric feature values are available")
    model = IsolationForest(random_state=42, contamination=contamination)
    labels = model.fit_predict(prepared)
    flagged_positions = [int(index) for index, label in enumerate(labels) if label == -1]
    metrics = {
        "anomaly_count": len(flagged_positions),
        "anomaly_rate": round(len(flagged_positions) / len(features), 6),
    }
    artifacts = {
        "flagged_positions": flagged_positions,
        "contamination": contamination,
        "feature_columns": [str(name) for name in features.columns],
    }
    return metrics, artifacts, ["Flagged positions are exploratory, not verified errors."]


def _period_index(parsed: pd.Series, frequency: str) -> pd.Series:
    if frequency == "M":
        return parsed.dt.to_period("M").dt.to_timestamp()
    if frequency == "H":
        return parsed.dt.to_period("H").dt.to_timestamp()
    return parsed.dt.to_period(frequency).dt.to_timestamp()


def _run_forecast(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    if roles is None or roles.datetime_column is None or roles.target is None:
        raise ValueError("Forecasting requires a confirmed datetime and numeric target")
    datetime_column = str(roles.datetime_column)
    target = str(roles.target)
    parsed = _parse_datetime(_series(frame, datetime_column))
    if parsed is None:
        raise ValueError("The confirmed datetime column is not parseable")
    values = pd.to_numeric(_series(frame, target), errors="coerce")
    frequency = str(params.get("period", params.get("freq", "D"))).upper()
    if frequency not in {"D", "W", "M", "H"}:
        raise ValueError("period must be one of D, W, M, or H")
    data = pd.DataFrame({"time": parsed, "value": values}).dropna()
    if data.empty:
        raise ApplicationBlocked("No valid datetime and numeric target pairs are available")
    data = data.assign(period=_period_index(data["time"], frequency))
    grouped = (
        data.groupby("period", as_index=False)["value"]
        .mean()
        .sort_values("period", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(grouped) < 2:
        raise ApplicationBlocked("Forecasting requires at least two aggregated time periods")
    split_index = int(len(grouped) * 0.8)
    split_index = max(1, min(split_index, len(grouped) - 1))
    train = grouped.iloc[:split_index]
    test = grouped.iloc[split_index:]
    train_max = pd.Timestamp(train["period"].max())
    test_min = pd.Timestamp(test["period"].min())
    if not train_max < test_min:
        raise ValueError("Chronological split validation failed")
    train_x = train["period"].map(lambda value: value.toordinal()).to_numpy().reshape(-1, 1)
    test_x = test["period"].map(lambda value: value.toordinal()).to_numpy().reshape(-1, 1)
    model = LinearRegression().fit(train_x, train["value"].to_numpy(dtype=float))
    predictions = model.predict(test_x)
    actual = test["value"].to_numpy(dtype=float)
    non_zero = actual != 0
    mape = (
        float(np.mean(np.abs((actual[non_zero] - predictions[non_zero]) / actual[non_zero])) * 100)
        if non_zero.any()
        else 0.0
    )
    naive = float(train["value"].iloc[-1])
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "mape": mape,
        "naive_last_value_mae": float(mean_absolute_error(actual, np.full(len(actual), naive))),
    }
    split_details = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "aggregated_periods": int(len(grouped)),
        "train_max_time": str(train_max),
        "test_min_time": str(test_min),
        "train_max_time_before_test_min_time": bool(train_max < test_min),
        "method": "chronological",
    }
    artifacts = {
        "split": split_details,
        "split_details": split_details,
        "period": frequency,
        "datetime_column": datetime_column,
        "target": target,
    }
    return metrics, artifacts, ["Time-based validation was used; no random split was applied."]


def _text_corpus(frame: pd.DataFrame, roles: ConfirmedRoles | None) -> pd.Series:
    if roles is None or not roles.text_columns:
        raise ValueError("Confirmed text columns are required")
    columns = [
        str(name) for name in roles.text_columns if str(name) in _column_names(frame)
    ]
    if not columns:
        raise ValueError("Confirmed text columns are not present in the dataset")
    return _select(frame, columns).fillna("").astype(str).agg(" ".join, axis=1)


def _run_text_classification(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    corpus = _text_corpus(frame, roles)
    target = _target_series(frame, roles)
    valid = target.notna()
    corpus = corpus.loc[valid].reset_index(drop=True)
    target = target.loc[valid].reset_index(drop=True)
    if target.nunique() < 2:
        raise ValueError("Text classification requires at least two confirmed labels")
    counts = target.value_counts()
    stratify = target if int(counts.min()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        corpus,
        target,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )
    if y_train.nunique() < 2:
        raise ValueError("The training split contains fewer than two labels")
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    classes = list(pipeline.named_steps["model"].classes_)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(
            precision_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "majority_class_baseline": float(y_test.value_counts(normalize=True).max()),
    }
    artifacts = {
        "classes": [str(label) for label in classes],
        "split_counts": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "total_rows": int(len(corpus)),
        },
        "label_confirmation_report": "Labels must be owner-confirmed before interpretation.",
    }
    messages = ["Labels must be owner-confirmed before interpreting these metrics."]
    return metrics, artifacts, messages


def _run_text_themes(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    corpus = _text_corpus(frame, roles)
    n_clusters = int(params.get("n_clusters", 3))
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1")
    if n_clusters > len(corpus):
        raise ValueError("n_clusters cannot exceed the number of text rows")
    vectorizer = TfidfVectorizer(max_features=2000)
    matrix = vectorizer.fit_transform(corpus)
    terms = np.asarray(vectorizer.get_feature_names_out())
    if not terms.size:
        raise ValueError("No usable terms were found in the confirmed text columns")
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(matrix)
    top_terms: dict[str, list[str]] = {}
    for label in sorted(set(labels.tolist())):
        indices = np.where(labels == label)[0]
        center = model.cluster_centers_[label]
        ranked = np.argsort(center)[::-1][:10]
        top_terms[str(label)] = [
            str(terms[index]) for index in ranked if float(center[index]) > 0
        ]
    cluster_sizes = {
        str(int(label)): int(count)
        for label, count in pd.Series(labels).value_counts().sort_index().items()
    }
    metrics = {"cluster_count": len(cluster_sizes)}
    artifacts = {
        "top_terms_per_cluster": top_terms,
        "cluster_sizes": cluster_sizes,
        "n_clusters": n_clusters,
    }
    messages = ["Text theme discovery is exploratory; themes are not confirmed labels."]
    return metrics, artifacts, messages


def execute_application(
    application_id: str,
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    approval: ApplicationApproval,
    *,
    params: dict[str, Any] | None = None,
    compatibility: CompatibilityResult | None = None,
) -> ExecutionResult:
    """Execute one approved predefined application or return a blocked/error result."""
    spec = get_application(application_id)
    params = params or {}
    effective = (
        compatibility
        if compatibility is not None
        else score_compatibility(frame, spec, roles=roles)
    )
    if effective.status not in {ApplicationStatus.READY, ApplicationStatus.LIMITED}:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=[
                f"Compatibility status {effective.status.value} does not allow execution."
            ],
        )
    if spec.requires_approval and not approval.application_approved:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=["Application approval is required before execution."],
        )
    if spec.is_model_based and not approval.model_training_approved:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=["Explicit model training approval is required before execution."],
        )
    if spec.requires_target:
        if not approval.target_confirmed:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The target column must be explicitly confirmed."],
            )
        if not approval.features_confirmed:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The feature columns must be explicitly confirmed."],
            )
        if roles is None or roles.target is None or not roles.features:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed target and feature roles are required."],
            )
    if spec.requires_confirmed_features:
        if not approval.features_confirmed:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The feature columns must be explicitly confirmed."],
            )
        if roles is None or not roles.features:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed feature roles are required."],
            )
    columns = _column_names(frame)
    if spec.requires_target and roles is not None and str(roles.target) not in columns:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=["The confirmed target column is not present in the dataset."],
        )
    if roles is not None:
        missing_features = [
            str(name) for name in roles.features if str(name) not in columns
        ]
        if missing_features:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed feature columns are missing from the dataset."],
            )
    if spec.requires_binary_target and roles is not None and roles.target is not None:
        target_values = frame[str(roles.target)].dropna().nunique()
        if target_values != 2:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The confirmed target must have exactly two non-null classes."],
            )
    if spec.requires_datetime:
        if roles is None or roles.datetime_column is None:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["A confirmed datetime column is required."],
            )
        if str(roles.datetime_column) not in columns:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The confirmed datetime column is not present in the dataset."],
            )
    if spec.min_text_columns > 0:
        text_columns = [str(name) for name in roles.text_columns] if roles else []
        valid_text = [name for name in text_columns if name in columns]
        if not valid_text:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed text columns are required."],
            )
    try:
        if spec.category == ApplicationCategory.AUTOMATIC:
            metrics, artifacts, messages = _run_automatic(spec, frame, roles)
        elif spec.id in {"classification", "churn_analysis"}:
            metrics, artifacts, messages = _run_classification(frame, roles)
        elif spec.id == "regression":
            metrics, artifacts, messages = _run_regression(frame, roles)
        elif spec.id == "segmentation":
            metrics, artifacts, messages = _run_segmentation(frame, roles, params)
        elif spec.id == "anomaly_detection":
            metrics, artifacts, messages = _run_anomaly(frame, roles, params)
        elif spec.id == "forecasting":
            metrics, artifacts, messages = _run_forecast(frame, roles, params)
        elif spec.id in {"sentiment_analysis", "text_classification"}:
            metrics, artifacts, messages = _run_text_classification(frame, roles)
        elif spec.id == "text_theme_discovery":
            metrics, artifacts, messages = _run_text_themes(frame, roles, params)
        else:
            raise ValueError(f"No executor implementation for {spec.id}")
        return _result(
            spec.id,
            ExecutionStatus.SUCCESS,
            metrics=metrics,
            artifacts=artifacts,
            messages=messages,
        )
    except ApplicationBlocked as exc:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=[str(exc)],
        )
    except Exception as exc:
        return _result(
            spec.id,
            ExecutionStatus.ERROR,
            messages=[f"{spec.name} execution failed: {exc}"],
        )
