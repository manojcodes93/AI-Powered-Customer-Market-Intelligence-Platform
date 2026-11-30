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
    adjusted_rand_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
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
from .interpretation import build_application_interpretation

MAX_PAIR_COUNT = 50
RANDOM_SEED = 42
CLUSTER_SEEDS = (42, 7, 19)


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
    spec: ApplicationSpec | None = None,
) -> ExecutionResult:
    resolved_spec = spec or get_application(application_id)
    plain_metrics = _plain(metrics or {})
    plain_artifacts = _plain(artifacts or {})
    plain_messages = [str(message) for message in messages or []]
    return ExecutionResult(
        application_id=application_id,
        status=status,
        metrics=plain_metrics,
        artifacts=plain_artifacts,
        messages=plain_messages,
        interpretation=build_application_interpretation(
            resolved_spec,
            status,
            plain_metrics,
            plain_artifacts,
            plain_messages,
        ),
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
        return None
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
    columns = [name for name in columns if data[name].nunique(dropna=True) > 1]
    data = data[columns]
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
            correlation = _safe_float(matrix.iloc[first_index, second_index])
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


def _eta_squared(values: pd.Series, labels: pd.Series) -> tuple[float | None, float | None]:
    data = pd.DataFrame(
        {"group": labels.astype(str), "value": _numeric_values(values)}
    ).dropna()
    if data.empty or data["group"].nunique() < 2:
        return None, None
    overall = float(data["value"].mean())
    total = float(((data["value"] - overall) ** 2).sum())
    if total <= 0:
        return None, None
    grouped = data.groupby("group")["value"].agg(["mean", "size"])
    between = float((grouped["size"] * (grouped["mean"] - overall) ** 2).sum())
    eta = max(0.0, min(1.0, between / total))
    contrast = float(grouped["mean"].max() - grouped["mean"].min())
    return eta, contrast


def _cramers_v(first: pd.Series, second: pd.Series) -> float | None:
    data = pd.DataFrame(
        {"a": first.astype(str), "b": second.astype(str)}
    ).replace("", np.nan).dropna()
    if data.empty or data["a"].nunique() < 2 or data["b"].nunique() < 2:
        return None
    table = pd.crosstab(data["a"], data["b"]).to_numpy(dtype=float)
    total = float(table.sum())
    if total <= 0:
        return None
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    usable = expected > 0
    if not usable.any():
        return None
    chi_square = float(
        (((table - expected) ** 2) / np.where(usable, expected, 1.0))[usable].sum()
    )
    denominator = min(table.shape[0] - 1, table.shape[1] - 1)
    if denominator <= 0:
        return None
    return float(np.sqrt((chi_square / total) / denominator))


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


def _bivariate_application(
    frame: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    numeric_names = _numeric_columns(frame)
    categorical_names = _categorical_columns(frame)
    _, _, all_numeric_pairs = _correlation_parts(frame)
    numeric_candidate_count = len(numeric_names) * (len(numeric_names) - 1) // 2
    categorical_numeric_candidate_count = len(categorical_names) * len(numeric_names)
    categorical_candidate_count = len(categorical_names) * (len(categorical_names) - 1) // 2
    candidate_count = (
        numeric_candidate_count
        + categorical_numeric_candidate_count
        + categorical_candidate_count
    )
    warnings: list[str] = []
    if candidate_count > MAX_PAIR_COUNT:
        warnings.append(
            f"Pairwise analysis was capped at {MAX_PAIR_COUNT} of {candidate_count} candidate pairs."
        )

    numeric_pairs = all_numeric_pairs[:MAX_PAIR_COUNT]
    remaining = MAX_PAIR_COUNT - len(numeric_pairs)

    categorical_numeric_pairs: list[dict[str, Any]] = []
    for name in numeric_names[:remaining]:
        for category in categorical_names:
            eta, contrast = _eta_squared(_series(frame, name), _series(frame, category))
            categorical_numeric_pairs.append(
                {
                    "column_a": category,
                    "column_b": name,
                    "eta_squared": eta,
                    "group_mean_contrast": contrast,
                }
            )
    categorical_numeric_pairs = categorical_numeric_pairs[:remaining]
    remaining = max(0, remaining - len(categorical_numeric_pairs))

    categorical_pairs: list[dict[str, Any]] = []
    for first_index, first in enumerate(categorical_names):
        if len(categorical_pairs) >= remaining:
            break
        for second in categorical_names[first_index + 1 :]:
            if len(categorical_pairs) >= remaining:
                break
            categorical_pairs.append(
                {
                    "column_a": first,
                    "column_b": second,
                    "cramers_v": _cramers_v(
                        _series(frame, first), _series(frame, second)
                    ),
                }
            )

    strong = [pair for pair in numeric_pairs if (pair["absolute_pearson_r"] or 0.0) >= 0.6]
    unavailable = sum(
        1
        for pair in categorical_numeric_pairs
        if pair["eta_squared"] is None
    ) + sum(1 for pair in categorical_pairs if pair["cramers_v"] is None)
    if unavailable:
        warnings.append(
            f"{unavailable} categorical pair(s) had insufficient variation; their association values are null."
        )
    metrics = {
        "numeric_pair_count": len(numeric_pairs),
        "categorical_numeric_pair_count": len(categorical_numeric_pairs),
        "categorical_pair_count": len(categorical_pairs),
        "strong_relationships": len(strong),
        "candidate_pair_count": candidate_count,
        "pair_cap": MAX_PAIR_COUNT,
    }
    artifacts = {
        "numeric_pairs": numeric_pairs,
        "categorical_numeric_pairs": categorical_numeric_pairs,
        "categorical_pairs": categorical_pairs,
        "strong_numeric_pairs": strong,
    }
    return metrics, artifacts, warnings


def _period_index(parsed: pd.Series, frequency: str) -> pd.Series:
    if frequency == "M":
        return parsed.dt.to_period("M").dt.to_timestamp()
    if frequency == "H":
        return parsed.dt.to_period("H").dt.to_timestamp()
    return parsed.dt.to_period(frequency).dt.to_timestamp()


def _trend_application(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    resolved = _resolve_datetime_column(frame, roles)
    if resolved is None:
        raise ApplicationBlocked("No parseable datetime column is available for trend analysis")
    datetime_column, parsed = resolved
    period = _period_index(parsed, "D")
    valid_periods = sorted(
        {
            str(value.date())
            for value in period.dropna().unique()
        }
    )
    trends: dict[str, dict[str, Any]] = {}
    skipped_columns: list[str] = []
    warnings: list[str] = []
    for name in _numeric_columns(frame):
        pairs = pd.DataFrame(
            {"period": period, "value": _numeric_values(_series(frame, name))}
        ).dropna()
        grouped = pairs.groupby("period")["value"].mean().sort_index(kind="mergesort")
        if len(grouped) < 2:
            skipped_columns.append(name)
            continue
        split_index = max(1, len(grouped) // 2)
        first = grouped.iloc[:split_index]
        second = grouped.iloc[split_index:]
        if first.empty or second.empty:
            skipped_columns.append(name)
            continue
        first_mean = float(first.mean())
        second_mean = float(second.mean())
        change = second_mean - first_mean
        if abs(change) < 1e-12:
            direction = "stable"
        elif change > 0:
            direction = "increasing"
        else:
            direction = "decreasing"
        ordinal = grouped.index.to_series().map(lambda value: value.toordinal()).to_numpy(dtype=float)
        slope = float(np.polyfit(ordinal, grouped.to_numpy(dtype=float), 1)[0])
        if abs(slope) < 1e-12:
            linear_direction = "stable"
        elif slope > 0:
            linear_direction = "increasing"
        else:
            linear_direction = "decreasing"
        trends[f"{datetime_column}:{name}"] = {
            "datetime_column": datetime_column,
            "value_column": name,
            "period_count": int(len(grouped)),
            "early_period_count": int(len(first)),
            "late_period_count": int(len(second)),
            "first_half_mean": first_mean,
            "second_half_mean": second_mean,
            "absolute_change": change,
            "percent_change": (
                change / first_mean * 100.0 if abs(first_mean) > 1e-12 else None
            ),
            "direction": direction,
            "linear_slope": slope,
            "linear_direction": linear_direction,
        }
        if abs(first_mean) <= 1e-12:
            warnings.append(f"Percent change for '{name}' is null because the early mean is zero.")
    metrics = {
        "period_count": len(valid_periods),
        "trend_count": len(trends),
        "increasing_trends": sum(
            1 for trend in trends.values() if trend["direction"] == "increasing"
        ),
        "decreasing_trends": sum(
            1 for trend in trends.values() if trend["direction"] == "decreasing"
        ),
        "linear_trend_count": sum(
            1 for trend in trends.values() if trend["linear_direction"] != "stable"
        ),
    }
    if len(valid_periods) < 4:
        warnings.append("Fewer than four periods are available; trend estimates will be weak.")
    artifacts = {
        "datetime_column": datetime_column,
        "periods": valid_periods,
        "trends": trends,
        "skipped_columns": skipped_columns,
    }
    return metrics, artifacts, warnings


def _outlier_application(
    frame: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    columns = _numeric_columns(frame)
    details: dict[str, dict[str, Any]] = {}
    bounds: dict[str, dict[str, float | None]] = {}
    counts: dict[str, int] = {}
    total = 0
    mad_fallback_count = 0
    warnings: list[str] = []
    for name in columns:
        values = _numeric_values(_series(frame, name)).dropna()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            method = "1.5_iqr"
            lower = float(q1 - 1.5 * iqr)
            upper = float(q3 + 1.5 * iqr)
        else:
            method = "mad_fallback"
            mad_fallback_count += 1
            median = float(values.median()) if not values.empty else 0.0
            mad = float((values - median).abs().median()) if not values.empty else 0.0
            lower = median - 3.0 * 1.4826 * mad
            upper = median + 3.0 * 1.4826 * mad
        count = int(((values < lower) | (values > upper)).sum())
        total += count
        details[name] = {
            "method": method,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_pct": round(count / len(values) if len(values) else 0.0, 6),
        }
        bounds[name] = {"lower": lower, "upper": upper}
        counts[name] = count
    if mad_fallback_count:
        warnings.append(
            f"{mad_fallback_count} numeric column(s) used MAD bounds because the IQR was zero."
        )
    metrics = {
        "numeric_columns_checked": len(columns),
        "outlier_count": total,
        "mad_fallback_columns": mad_fallback_count,
    }
    artifacts = {"columns": details, "bounds": bounds, "counts": counts}
    return metrics, artifacts, warnings


def _run_automatic(
    spec: ApplicationSpec,
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    messages = ["Aggregate-only outputs; no raw rows were included."]
    if spec.id == "data_quality_report":
        metrics, artifacts = _quality_application(frame)
    elif spec.id == "statistical_summary":
        metrics, artifacts = _statistical_application(frame)
    elif spec.id == "correlation_analysis":
        metrics, artifacts = _correlation_application(frame)
        if metrics["pair_count"] == 0:
            messages.append("Fewer than two non-constant numeric columns were available.")
    elif spec.id == "univariate_eda":
        metrics, artifacts = _univariate_application(frame)
    elif spec.id == "bivariate_eda":
        metrics, artifacts, warnings = _bivariate_application(frame)
        messages.extend(warnings)
    elif spec.id == "trend_analysis":
        metrics, artifacts, warnings = _trend_application(frame, roles)
        messages.extend(warnings)
    elif spec.id == "outlier_detection":
        metrics, artifacts, warnings = _outlier_application(frame)
        messages.extend(warnings)
    else:
        raise ValueError(f"No automatic implementation for {spec.id}")
    return metrics, artifacts, messages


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


def _temporary_column(existing: list[str]) -> str:
    candidate = "__marketmind_target__"
    while candidate in existing:
        candidate += "_"
    return candidate


def _drop_duplicate_rows(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, int]:
    marker = _temporary_column([str(name) for name in features.columns])
    combined = features.copy()
    combined[marker] = target.to_numpy()
    removed = int(combined.duplicated().sum())
    combined = combined.drop_duplicates().reset_index(drop=True)
    return combined.drop(columns=marker), combined[marker], removed


def _numeric_frame(features: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    numeric = features.apply(pd.to_numeric, errors="coerce").astype(float)
    valid = numeric.notna().all(axis=1)
    rows_dropped = int((~valid).sum())
    return numeric.loc[valid].reset_index(drop=True), rows_dropped


def _select_positive_label(counts: pd.Series, application_id: str) -> Any | None:
    if application_id != "churn_analysis":
        return None
    labels = list(counts.index)
    normalized: dict[str, Any] = {}
    for label in labels:
        normalized.setdefault(str(label).strip().lower(), label)
    for token in ("1", "true", "yes", "y", "churn", "churned"):
        if token in normalized:
            return normalized[token]
    churn_like = [
        label
        for label in labels
        if any(
            token in str(label).strip().lower()
            for token in ("churn", "cancel", "attrit", "left", "lost")
        )
    ]
    if churn_like:
        return sorted(churn_like, key=lambda label: str(label).lower())[0]
    return min(labels, key=lambda label: (int(counts[label]), str(label)))


def _classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    classes: list[Any],
    scores: np.ndarray | None,
    positive_label: Any | None,
    messages: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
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
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    per_class: dict[str, dict[str, Any]] = {}
    for index, label in enumerate(classes):
        per_class[str(label)] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    metrics["majority_class_baseline"] = float(
        y_true.value_counts(normalize=True).max()
    )
    if len(classes) != 2:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["positive_label_prevalence"] = None
        messages.append("ROC-AUC and PR-AUC require exactly two classes; values are null.")
        return metrics, per_class

    positive = positive_label if positive_label in classes else classes[1]
    if positive_label is not None and positive_label not in classes:
        messages.append("The requested positive label is absent from the fitted classes.")
    binary_true = (y_true == positive).astype(int)
    if scores is not None and binary_true.nunique() == 2:
        positive_index = classes.index(positive)
        positive_scores = np.asarray(scores)[:, positive_index]
        metrics["roc_auc"] = float(roc_auc_score(binary_true, positive_scores))
        metrics["pr_auc"] = float(average_precision_score(binary_true, positive_scores))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        messages.append("Binary ranking metrics are null because class scores were unavailable.")
    metrics["positive_label_prevalence"] = float(binary_true.mean())
    return metrics, per_class


def _run_classification(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    spec: ApplicationSpec,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles)
    target = _target_series(frame, roles)
    valid = target.notna()
    features = features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].reset_index(drop=True)
    if target.nunique() < 2:
        raise ValueError("Classification requires at least two target classes")
    features, target, duplicates = _drop_duplicate_rows(features, target)
    counts = target.value_counts()
    classes = sorted(counts.index.tolist(), key=lambda label: str(label))
    messages: list[str] = []
    if duplicates:
        messages.append(f"{duplicates} exact duplicate rows were removed before the split.")
    minority_count = int(counts.min())
    minority_share = minority_count / len(target)
    if minority_share < 0.1:
        messages.append(
            f"The minority class is {minority_share:.1%}; use PR-AUC and recall, not accuracy alone."
        )
    if minority_count < 10:
        messages.append("The minority class has fewer than 10 rows; metrics will be unstable.")
    positive_label = _select_positive_label(counts, spec.id)
    stratify = target if minority_count >= 2 else None
    if stratify is not None and int(np.ceil(len(target) * 0.25)) < len(classes):
        stratify = None
        messages.append("Stratification was skipped because the test split is smaller than the class count.")
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=stratify,
    )
    if y_train.nunique() < 2:
        raise ValueError("The training split contains fewer than two target classes")
    pipeline = Pipeline(
        [
            ("preprocess", _tabular_preprocessor(features)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    fitted_classes = list(pipeline.named_steps["model"].classes_)
    scores = pipeline.predict_proba(x_test) if len(fitted_classes) == 2 else None
    metrics, per_class = _classification_metrics(
        y_test, predictions, fitted_classes, scores, positive_label, messages
    )
    matrix = confusion_matrix(y_test, predictions, labels=fitted_classes)
    artifacts = {
        "classes": [str(label) for label in fitted_classes],
        "confusion_matrix": [[int(value) for value in row] for row in matrix],
        "split_counts": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "total_rows": int(len(features)),
        },
        "class_counts": {
            str(label): int(count) for label, count in counts.items()
        },
        "duplicate_rows_removed": duplicates,
        "per_class_metrics": per_class,
    }
    if positive_label is not None:
        artifacts["positive_label"] = _plain(positive_label)
    return metrics, artifacts, messages


def _regression_metrics(
    actual: np.ndarray,
    predictions: np.ndarray,
    baseline: np.ndarray,
    messages: list[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    constant_target = np.unique(actual).size < 2
    if constant_target:
        messages.append("R² is null because the test target is constant.")
    r2_model = None if constant_target else _safe_float(r2_score(actual, predictions))
    r2_baseline = None if constant_target else _safe_float(r2_score(actual, baseline))
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "r2": r2_model,
        "mean_baseline_mae": float(mean_absolute_error(actual, baseline)),
        "mean_baseline_rmse": float(np.sqrt(mean_squared_error(actual, baseline))),
        "mean_baseline_r2": r2_baseline,
    }
    baseline_metrics = {
        "mae": metrics["mean_baseline_mae"],
        "rmse": metrics["mean_baseline_rmse"],
        "r2": r2_baseline,
    }
    residuals = actual - predictions
    residual_summary = {
        "mean": float(np.mean(residuals)) if residuals.size else None,
        "std": float(np.std(residuals, ddof=1)) if residuals.size > 1 else None,
        "min": float(np.min(residuals)) if residuals.size else None,
        "max": float(np.max(residuals)) if residuals.size else None,
    }
    return metrics, baseline_metrics, residual_summary


def _run_regression(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles)
    target = _numeric_values(_target_series(frame, roles))
    valid = target.notna()
    invalid_count = int((~valid).sum())
    features = features.loc[valid].reset_index(drop=True)
    target = target.loc[valid].astype(float).reset_index(drop=True)
    if target.empty:
        raise ValueError("Regression requires a numeric target with valid values")
    features, target, duplicates = _drop_duplicate_rows(features, target)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=RANDOM_SEED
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
    messages: list[str] = []
    if invalid_count:
        messages.append(f"{invalid_count} rows with invalid target values were dropped.")
    if duplicates:
        messages.append(f"{duplicates} exact duplicate rows were removed before the split.")
    metrics, baseline_metrics, residual_summary = _regression_metrics(
        actual, predictions, baseline, messages
    )
    artifacts = {
        "split_counts": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "total_rows": int(len(features)),
        },
        "model": "linear_regression",
        "duplicate_rows_removed": duplicates,
        "residual_summary": residual_summary,
        "baseline_metrics": baseline_metrics,
    }
    return metrics, artifacts, messages


def _k_candidates(n_rows: int, requested: int) -> list[int]:
    upper = min(6, max(1, n_rows - 1))
    return sorted({requested, *range(2, upper + 1)})


def _cluster_center_vector(center: Any) -> np.ndarray:
    if hasattr(center, "toarray"):
        return np.asarray(center.toarray()).ravel()
    return np.asarray(center).ravel()


def _sweep_k(data: Any, candidates: list[int]) -> list[dict[str, Any]]:
    sweep: list[dict[str, Any]] = []
    row_count = int(data.shape[0]) if hasattr(data, "shape") else len(data)
    for k in candidates:
        model = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = model.fit_predict(data)
        entry: dict[str, Any] = {
            "k": k,
            "inertia": _safe_float(model.inertia_),
            "silhouette": None,
        }
        if 2 <= k <= row_count - 1 and len(np.unique(labels)) > 1:
            entry["silhouette"] = _safe_float(silhouette_score(data, labels))
        sweep.append(entry)
    return sweep


def _select_k(sweep: list[dict[str, Any]], requested: int) -> int:
    valid = [entry for entry in sweep if entry["silhouette"] is not None]
    if not valid:
        return requested
    winner = max(valid, key=lambda entry: (entry["silhouette"], -entry["k"]))
    return int(winner["k"])


def _stability_scores(data: Any, n_clusters: int) -> dict[str, Any]:
    if n_clusters < 2:
        return {
            "seeds": [],
            "adjusted_rand_scores": [],
            "mean_adjusted_rand": None,
        }
    reference = KMeans(
        n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10
    ).fit_predict(data)
    scores: list[float | None] = []
    for seed in CLUSTER_SEEDS:
        labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(data)
        scores.append(_safe_float(adjusted_rand_score(reference, labels)))
    usable = [score for score in scores if score is not None]
    return {
        "seeds": list(CLUSTER_SEEDS),
        "adjusted_rand_scores": scores,
        "mean_adjusted_rand": float(np.mean(usable)) if usable else None,
    }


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
    numeric, rows_dropped = _numeric_frame(features)
    if numeric.empty:
        raise ValueError("No numeric feature values are available")
    scaler = StandardScaler()
    prepared = scaler.fit_transform(numeric)
    candidates = _k_candidates(len(numeric), n_clusters)
    sweep = _sweep_k(prepared, candidates)
    selected_k = _select_k(sweep, n_clusters)
    model = KMeans(n_clusters=selected_k, random_state=RANDOM_SEED, n_init=10)
    labels = model.fit_predict(prepared)
    stability = _stability_scores(prepared, selected_k)
    selected_entry = next(
        (entry for entry in sweep if entry["k"] == selected_k),
        {"silhouette": None},
    )
    centers = scaler.inverse_transform(model.cluster_centers_)
    feature_columns = [str(name) for name in numeric.columns]
    cluster_centers = [
        {
            feature_columns[index]: _safe_float(value)
            for index, value in enumerate(center)
        }
        for center in centers
    ]
    metrics: dict[str, Any] = {
        "inertia": _safe_float(model.inertia_),
        "silhouette_score": selected_entry["silhouette"],
        "stability_adjusted_rand": stability["mean_adjusted_rand"],
        "cluster_count": int(selected_k),
    }
    artifacts = {
        "cluster_sizes": {
            str(int(label)): int(count)
            for label, count in pd.Series(labels).value_counts().sort_index().items()
        },
        "cluster_centers": cluster_centers,
        "feature_columns": feature_columns,
        "n_clusters": selected_k,
        "k_sweep": sweep,
        "stability": stability,
        "rows_dropped": rows_dropped,
    }
    messages = ["Cluster assignments require business interpretation."]
    if rows_dropped:
        messages.append(f"{rows_dropped} rows with missing numeric features were dropped.")
    if selected_entry["silhouette"] is None:
        messages.append("Silhouette is null for the selected cluster count.")
    if stability["mean_adjusted_rand"] is None:
        messages.append("Seed stability is null for a single cluster.")
    return metrics, artifacts, messages


def _run_anomaly(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    features = _feature_frame(frame, roles, numeric_only=True)
    contamination = float(params.get("contamination", 0.05))
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5")
    numeric, rows_dropped = _numeric_frame(features)
    if numeric.empty:
        raise ValueError("No numeric feature values are available")
    prepared = StandardScaler().fit_transform(numeric)
    model = IsolationForest(random_state=RANDOM_SEED, contamination=contamination)
    labels = model.fit_predict(prepared)
    flagged_positions = [int(index) for index, label in enumerate(labels) if label == -1]
    metrics = {
        "anomaly_count": len(flagged_positions),
        "anomaly_rate": round(len(flagged_positions) / len(numeric), 6),
    }
    artifacts = {
        "flagged_positions": flagged_positions,
        "contamination": contamination,
        "feature_columns": [str(name) for name in numeric.columns],
        "rows_dropped": rows_dropped,
    }
    messages = ["Flagged positions are exploratory, not verified errors."]
    if rows_dropped:
        messages.append(f"{rows_dropped} rows with missing numeric features were dropped.")
    return metrics, artifacts, messages


def _forecast_metrics(
    actual: np.ndarray,
    predictions: np.ndarray,
    naive: np.ndarray,
    messages: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    non_zero = actual != 0
    if not non_zero.any():
        messages.append("MAPE is null because no non-zero actual periods were available.")
    model_mape = (
        float(
            np.mean(
                np.abs(
                    (actual[non_zero] - predictions[non_zero]) / actual[non_zero]
                )
            )
            * 100
        )
        if non_zero.any()
        else None
    )
    naive_mape = (
        float(
            np.mean(np.abs((actual[non_zero] - naive[non_zero]) / actual[non_zero])) * 100
        )
        if non_zero.any()
        else None
    )
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
        "mape": model_mape,
        "mape_rows_used": int(non_zero.sum()),
        "naive_last_value_mae": float(mean_absolute_error(actual, naive)),
        "naive_last_value_rmse": float(np.sqrt(mean_squared_error(actual, naive))),
        "naive_last_value_mape": naive_mape,
    }
    baseline_metrics = {
        "mae": metrics["naive_last_value_mae"],
        "rmse": metrics["naive_last_value_rmse"],
        "mape": naive_mape,
        "mape_rows_used": int(non_zero.sum()),
    }
    return metrics, baseline_metrics


def _run_forecast(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    if roles is None or roles.datetime_column is None or roles.target is None:
        raise ValueError("Forecasting requires a confirmed datetime and numeric target")
    datetime_column = str(roles.datetime_column)
    target = str(roles.target)
    if datetime_column not in _column_names(frame) or target not in _column_names(frame):
        raise ValueError("Confirmed forecasting columns are not present in the dataset")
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
    train = grouped.iloc[:split_index].copy()
    test = grouped.iloc[split_index:].copy()
    train_max = pd.Timestamp(train["period"].max())
    test_min = pd.Timestamp(test["period"].min())
    if not train_max < test_min:
        raise ValueError("Chronological split validation failed")
    lag_column = f"{target}_lag_1"
    grouped[lag_column] = grouped["value"].shift(1)
    train = grouped.iloc[:split_index].copy()
    test = grouped.iloc[split_index:].copy()
    ordinal_column = "period_ordinal"
    grouped[ordinal_column] = grouped["period"].map(
        lambda value: float(value.toordinal())
    )
    train = grouped.iloc[:split_index].copy()
    test = grouped.iloc[split_index:].copy()
    lagged_train = train.iloc[1:]
    messages = ["Time-based validation was used; no random split was applied."]
    if len(lagged_train) >= 2:
        feature_columns = [lag_column]
        train_x = lagged_train[feature_columns].to_numpy(dtype=float)
        train_y = lagged_train["value"].to_numpy(dtype=float)
        test_x = test[feature_columns].to_numpy(dtype=float)
        lag_used = True
    else:
        feature_columns = [ordinal_column]
        train_x = train[feature_columns].to_numpy(dtype=float)
        train_y = train["value"].to_numpy(dtype=float)
        test_x = test[feature_columns].to_numpy(dtype=float)
        lag_used = False
        messages.append(
            "The lag-1 feature was unavailable for training; a time-ordinal trend was used."
        )
    model = LinearRegression().fit(train_x, train_y)
    predictions = np.asarray(model.predict(test_x), dtype=float)
    actual = test["value"].to_numpy(dtype=float)
    naive_value = float(train["value"].iloc[-1])
    naive = np.full(len(actual), naive_value)
    metrics, baseline_metrics = _forecast_metrics(actual, predictions, naive, messages)
    if len(grouped) < 8:
        messages.append("Fewer than eight aggregated periods are available; forecasts will be weak.")
    split_details = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "aggregated_periods": int(len(grouped)),
        "train_max_time": str(train_max),
        "test_min_time": str(test_min),
        "train_max_time_before_test_min_time": bool(train_max < test_min),
        "method": "chronological",
        "lag_used": lag_used,
        "feature_columns": feature_columns,
    }
    artifacts = {
        "split": split_details,
        "split_details": split_details,
        "period": frequency,
        "datetime_column": datetime_column,
        "target": target,
        "lag_column": lag_column,
        "aggregated_periods": [
            str(value) for value in grouped["period"].tolist()
        ],
        "baseline_metrics": baseline_metrics,
    }
    return metrics, artifacts, messages


def _normalize_text(corpus: pd.Series) -> pd.Series:
    return (
        corpus.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def _text_corpus(frame: pd.DataFrame, roles: ConfirmedRoles | None) -> pd.Series:
    if roles is None or not roles.text_columns:
        raise ValueError("Confirmed text columns are required")
    columns = [
        str(name) for name in roles.text_columns if str(name) in _column_names(frame)
    ]
    if not columns:
        raise ValueError("Confirmed text columns are not present in the dataset")
    combined = _select(frame, columns).fillna("").astype(str).agg(" ".join, axis=1)
    return _normalize_text(combined)


def _drop_duplicate_text(
    corpus: pd.Series,
    target: pd.Series,
) -> tuple[pd.Series, pd.Series, int]:
    marker = "__marketmind_text__"
    data = pd.DataFrame(
        {"text": corpus.to_numpy(), "target": target.to_numpy(), marker: corpus.to_numpy()}
    )
    removed = int(data.duplicated(subset=["text", "target"]).sum())
    data = data.drop_duplicates(subset=["text", "target"]).reset_index(drop=True)
    return data["text"], data["target"], removed


def _run_text_classification(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    corpus = _normalize_text(_text_corpus(frame, roles))
    target = _target_series(frame, roles)
    valid = target.notna()
    corpus = corpus.loc[valid].reset_index(drop=True)
    target = target.loc[valid].reset_index(drop=True)
    if target.nunique() < 2:
        raise ValueError("Text classification requires at least two confirmed labels")
    corpus, target, duplicates = _drop_duplicate_text(corpus, target)
    counts = target.value_counts()
    classes = sorted(counts.index.tolist(), key=lambda label: str(label))
    messages: list[str] = []
    if duplicates:
        messages.append(f"{duplicates} exact duplicate text rows were removed before the split.")
    stratify = target if int(counts.min()) >= 2 else None
    if stratify is not None and int(np.ceil(len(target) * 0.25)) < len(classes):
        stratify = None
        messages.append("Stratification was skipped because the test split is smaller than the label count.")
    x_train, x_test, y_train, y_test = train_test_split(
        corpus,
        target,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=stratify,
    )
    if y_train.nunique() < 2:
        raise ValueError("The training split contains fewer than two labels")
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    min_df=1,
                    ngram_range=(1, 2),
                ),
            ),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    fitted_classes = list(pipeline.named_steps["model"].classes_)
    scores = pipeline.predict_proba(x_test) if len(fitted_classes) == 2 else None
    metrics, per_class = _classification_metrics(
        y_test, predictions, fitted_classes, scores, None, messages
    )
    matrix = confusion_matrix(y_test, predictions, labels=fitted_classes)
    artifacts = {
        "classes": [str(label) for label in fitted_classes],
        "confusion_matrix": [[int(value) for value in row] for row in matrix],
        "split_counts": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "total_rows": int(len(corpus)),
        },
        "class_counts": {
            str(label): int(count) for label, count in counts.items()
        },
        "duplicate_rows_removed": duplicates,
        "per_class_metrics": per_class,
        "label_confirmation_report": "Labels must be owner-confirmed before interpretation.",
    }
    messages.append("Labels must be owner-confirmed before interpreting these metrics.")
    return metrics, artifacts, messages


def _run_text_themes(
    frame: pd.DataFrame,
    roles: ConfirmedRoles | None,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    corpus = _normalize_text(_text_corpus(frame, roles)).reset_index(drop=True)
    n_clusters = int(params.get("n_clusters", 3))
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1")
    if n_clusters > len(corpus):
        raise ValueError("n_clusters cannot exceed the number of text rows")
    data = pd.DataFrame({"text": corpus.to_numpy()})
    duplicates = int(data.duplicated().sum())
    corpus = data.drop_duplicates().reset_index(drop=True)["text"]
    if corpus.empty:
        raise ValueError("No usable text rows remain after deduplication")
    min_df = 2 if len(corpus) >= 10 else 1
    vectorizer = TfidfVectorizer(
        max_features=2000,
        min_df=min_df,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(corpus)
    if matrix.shape[1] == 0 and min_df != 1:
        vectorizer = TfidfVectorizer(
            max_features=2000,
            min_df=1,
            ngram_range=(1, 2),
        )
        matrix = vectorizer.fit_transform(corpus)
    terms = np.asarray(vectorizer.get_feature_names_out())
    if not terms.size:
        raise ValueError("No usable terms were found in the confirmed text columns")
    candidates = _k_candidates(len(corpus), n_clusters)
    sweep = _sweep_k(matrix, candidates)
    selected_k = _select_k(sweep, n_clusters)
    model = KMeans(n_clusters=selected_k, random_state=RANDOM_SEED, n_init=10)
    labels = model.fit_predict(matrix)
    stability = _stability_scores(matrix, selected_k)
    selected_entry = next(
        (entry for entry in sweep if entry["k"] == selected_k),
        {"silhouette": None},
    )
    top_terms: dict[str, list[str]] = {}
    for label in sorted(set(labels.tolist())):
        indices = np.where(labels == label)[0]
        if indices.size == 0:
            continue
        center = np.asarray(model.cluster_centers_[label]).ravel()
        ranked = np.argsort(center)[::-1][:10]
        top_terms[str(label)] = [
            str(terms[index]) for index in ranked if float(center[index]) > 0
        ]
    cluster_sizes = {
        str(int(label)): int(count)
        for label, count in pd.Series(labels).value_counts().sort_index().items()
    }
    metrics = {
        "cluster_count": int(selected_k),
        "silhouette_score": selected_entry["silhouette"],
        "stability_adjusted_rand": stability["mean_adjusted_rand"],
    }
    artifacts = {
        "top_terms_per_cluster": top_terms,
        "cluster_sizes": cluster_sizes,
        "n_clusters": selected_k,
        "k_sweep": sweep,
        "stability": stability,
        "duplicate_rows_removed": duplicates,
    }
    messages = ["Text theme discovery is exploratory; themes are not confirmed labels."]
    if duplicates:
        messages.append(f"{duplicates} exact duplicate text rows were removed before clustering.")
    if selected_entry["silhouette"] is None:
        messages.append("Silhouette is null for the selected theme count.")
    if stability["mean_adjusted_rand"] is None:
        messages.append("Seed stability is null for a single theme.")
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
    effective = score_compatibility(frame, spec, roles=roles)
    _ = compatibility
    allowed_statuses = {ApplicationStatus.READY, ApplicationStatus.LIMITED}
    if (
        spec.category is ApplicationCategory.AUTOMATIC
        and effective.status is ApplicationStatus.NEEDS_INFORMATION
        and not effective.missing
    ):
        allowed_statuses.add(ApplicationStatus.NEEDS_INFORMATION)
    if effective.status not in allowed_statuses:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=[
                f"Compatibility status {effective.status.value} does not allow execution."
            ],
            spec=spec,
        )
    if spec.requires_approval and not approval.application_approved:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=["Application approval is required before execution."],
            spec=spec,
        )
    if spec.is_model_based and not approval.model_training_approved:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=["Explicit model training approval is required before execution."],
            spec=spec,
        )
    if spec.requires_target:
        if not approval.target_confirmed:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The target column must be explicitly confirmed."],
                spec=spec,
            )
        if not approval.features_confirmed:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The feature columns must be explicitly confirmed."],
                spec=spec,
            )
        if roles is None or roles.target is None or not roles.features:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed target and feature roles are required."],
                spec=spec,
            )
    if spec.requires_confirmed_features:
        if not approval.features_confirmed:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The feature columns must be explicitly confirmed."],
                spec=spec,
            )
        if roles is None or not roles.features:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed feature roles are required."],
                spec=spec,
            )
    columns = _column_names(frame)
    if spec.requires_target and roles is not None and str(roles.target) not in columns:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=["The confirmed target column is not present in the dataset."],
            spec=spec,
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
                spec=spec,
            )
    if spec.requires_binary_target and roles is not None and roles.target is not None:
        target_values = frame[str(roles.target)].dropna().nunique()
        if target_values != 2:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["The confirmed target must have exactly two non-null classes."],
                spec=spec,
            )
    if spec.requires_datetime:
        if roles is not None and roles.datetime_column is not None:
            datetime_column = str(roles.datetime_column)
            if datetime_column not in columns:
                return _result(
                    spec.id,
                    ExecutionStatus.BLOCKED,
                    messages=["The confirmed datetime column is not present in the dataset."],
                    spec=spec,
                )
            if _parse_datetime(_series(frame, datetime_column)) is None:
                return _result(
                    spec.id,
                    ExecutionStatus.BLOCKED,
                    messages=["The confirmed datetime column is not parseable."],
                    spec=spec,
                )
        elif _resolve_datetime_column(frame, roles) is None:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["A parseable datetime column is required."],
                spec=spec,
            )
    if spec.min_text_columns > 0:
        text_columns = [str(name) for name in roles.text_columns] if roles else []
        valid_text = [name for name in text_columns if name in columns]
        if not valid_text:
            return _result(
                spec.id,
                ExecutionStatus.BLOCKED,
                messages=["Confirmed text columns are required."],
                spec=spec,
            )
    try:
        if spec.category is ApplicationCategory.AUTOMATIC:
            metrics, artifacts, messages = _run_automatic(spec, frame, roles)
        elif spec.id in {"classification", "churn_analysis"}:
            metrics, artifacts, messages = _run_classification(frame, roles, spec)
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
            spec=spec,
        )
    except ApplicationBlocked as exc:
        return _result(
            spec.id,
            ExecutionStatus.BLOCKED,
            messages=[str(exc)],
            spec=spec,
        )
    except Exception as exc:
        return _result(
            spec.id,
            ExecutionStatus.ERROR,
            messages=[f"{spec.name} execution failed: {exc}"],
            spec=spec,
        )
