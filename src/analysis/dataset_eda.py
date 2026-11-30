from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
import math
import re

import numpy as np
import pandas as pd

from src.analysis.visualizations import (
    plot_categorical_counts,
    plot_datetime_trend,
    plot_numeric_distribution,
)
from src.data.quality import QualityReport
from src.data.schema import SchemaResult

NUMERIC_SUMMARY_COLUMNS = [
    "column",
    "count",
    "null_count",
    "mean",
    "std",
    "min",
    "q25",
    "median",
    "q75",
    "max",
    "skew",
]
CATEGORICAL_SUMMARY_COLUMNS = ["column", "unique_count", "null_count", "top_values"]
KNOWN_LOGICAL_TYPES = {"numeric", "datetime", "categorical", "text", "boolean"}


@dataclass
class Finding:
    """One deterministic, evidence-backed EDA observation."""

    id: str
    category: str
    statement: str
    evidence: dict[str, Any]
    severity: str = "info"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the finding."""
        return {
            "id": str(self.id),
            "category": str(self.category),
            "statement": str(self.statement),
            "evidence": _json_safe(self.evidence),
            "severity": str(self.severity),
        }


@dataclass
class EDAResult:
    """Dataset-agnostic EDA outputs with summaries, findings, and plots."""

    summary: dict[str, Any]
    numeric_summary: pd.DataFrame
    categorical_summary: pd.DataFrame
    correlations: pd.DataFrame
    outliers: dict[str, list[Any]]
    trends: dict[str, dict[str, Any]]
    findings: list[Finding]
    plots: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the EDA result."""
        return {
            "summary": _json_safe(self.summary),
            "numeric_summary": _json_safe(self.numeric_summary.to_dict(orient="records")),
            "categorical_summary": _json_safe(
                self.categorical_summary.to_dict(orient="records")
            ),
            "correlations": _json_safe(self.correlations.to_dict(orient="records")),
            "outliers": _json_safe(self.outliers),
            "trends": _json_safe(self.trends),
            "findings": [finding.to_dict() for finding in self.findings],
            "plots": _json_safe(self.plots),
        }


def _is_missing(value: Any) -> bool:
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    return False


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if _is_missing(value):
        return None
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if _is_missing(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _slug(value: Any) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()
    return cleaned or "value"


def _display(value: Any, limit: int = 60) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _column_series(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    for column in frame.columns:
        if str(column) == name:
            return frame[column]
    raise KeyError(name)


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        try:
            return pd.to_datetime(series, errors="coerce")
        except (TypeError, ValueError, OverflowError):
            return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")


def _infer_logical_type(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    values = series.dropna().astype(str).str.strip()
    values = values[values.ne("")]
    if values.empty:
        return "categorical"

    numeric_ratio = float(pd.to_numeric(values, errors="coerce").notna().mean())
    if numeric_ratio >= 0.9:
        return "numeric"

    parsed = _parse_datetime_series(values)
    if float(parsed.notna().mean()) >= 0.9:
        return "datetime"

    unique_count = int(values.nunique())
    unique_ratio = unique_count / len(values)
    mean_length = float(values.str.len().mean())
    mean_words = float(values.str.split().str.len().mean())
    if mean_length >= 40 or mean_words >= 8:
        return "text"
    if unique_ratio <= 0.5 or (unique_count <= 20 and mean_length <= 30):
        return "categorical"
    return "text"


def _schema_type_map(schema: SchemaResult | None, frame: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if schema is None:
        return mapping

    for column in schema.columns:
        logical_type = str(column.logical_type)
        for key in (column.name, column.original_name):
            if key is not None:
                mapping[str(key)] = logical_type
        normalized = schema.column_mapping.get(str(column.original_name))
        if normalized is not None:
            mapping[str(normalized)] = logical_type

    for original, normalized in schema.column_mapping.items():
        normalized_name = str(normalized)
        if normalized_name not in mapping and str(original) in mapping:
            mapping[normalized_name] = mapping[str(original)]

    return mapping


def _logical_types(frame: pd.DataFrame, schema: SchemaResult | None) -> dict[str, str]:
    schema_map = _schema_type_map(schema, frame)
    result: dict[str, str] = {}
    for column in frame.columns:
        name = str(column)
        logical_type = schema_map.get(name)
        if logical_type not in KNOWN_LOGICAL_TYPES:
            logical_type = _infer_logical_type(_column_series(frame, name))
        result[name] = logical_type
    return result


def _column_groups(frame: pd.DataFrame, types: dict[str, str]) -> dict[str, list[str]]:
    names = [str(column) for column in frame.columns]
    return {
        "numeric": [name for name in names if types[name] == "numeric"],
        "categorical": [
            name for name in names if types[name] in {"categorical", "boolean"}
        ],
        "datetime": [name for name in names if types[name] == "datetime"],
        "text": [name for name in names if types[name] == "text"],
    }


def _numeric_series(series: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(series, errors="coerce").astype(float)
    except (TypeError, ValueError):
        return pd.Series(np.nan, index=series.index, dtype=float)


def _numeric_summary(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in columns:
        values = _numeric_series(_column_series(frame, column)).dropna()
        rows.append(
            {
                "column": column,
                "count": int(values.size),
                "null_count": int(len(frame) - values.size),
                "mean": _safe_float(values.mean()),
                "std": _safe_float(values.std()),
                "min": _safe_float(values.min()),
                "q25": _safe_float(values.quantile(0.25)),
                "median": _safe_float(values.median()),
                "q75": _safe_float(values.quantile(0.75)),
                "max": _safe_float(values.max()),
                "skew": _safe_float(values.skew()),
            }
        )
    return pd.DataFrame(rows, columns=NUMERIC_SUMMARY_COLUMNS)


def _categorical_summary(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    max_top_values: int,
) -> pd.DataFrame:
    top_n = max(0, int(max_top_values))
    rows: list[dict[str, Any]] = []
    for column in columns:
        series = _column_series(frame, column)
        counts = series.dropna().astype(str).value_counts().head(top_n)
        top_values = ", ".join(
            f"{str(value)} ({int(count)})" for value, count in counts.items()
        )
        rows.append(
            {
                "column": column,
                "unique_count": int(series.nunique(dropna=True)),
                "null_count": int(series.isna().sum()),
                "top_values": top_values,
            }
        )
    return pd.DataFrame(rows, columns=CATEGORICAL_SUMMARY_COLUMNS)


def _correlations(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame()
    data = pd.DataFrame(
        {name: _numeric_series(_column_series(frame, name)) for name in columns},
        index=frame.index,
    )
    try:
        return data.corr(method="pearson").reindex(index=columns, columns=columns)
    except Exception:
        return pd.DataFrame()


def _iqr_bounds(values: pd.Series) -> tuple[float | None, float | None]:
    valid = values.dropna()
    if valid.empty:
        return None, None
    q1 = _safe_float(valid.quantile(0.25))
    q3 = _safe_float(valid.quantile(0.75))
    if q1 is None or q3 is None:
        return None, None
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _outliers(frame: pd.DataFrame, columns: list[str]) -> dict[str, list[Any]]:
    outliers: dict[str, list[Any]] = {}
    for column in columns:
        values = _numeric_series(_column_series(frame, column)).dropna()
        lower, upper = _iqr_bounds(values)
        if lower is None or upper is None:
            continue
        selected = values[(values < lower) | (values > upper)]
        converted = [
            item
            for item in (_safe_float(value) for value in selected.tolist())
            if item is not None
        ]
        if converted:
            outliers[column] = converted
    return outliers


def _trends(
    frame: pd.DataFrame,
    datetime_columns: list[str],
    numeric_columns: list[str],
) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    trends: dict[str, dict[str, Any]] = {}
    pairs: list[tuple[str, str]] = []

    for datetime_column in datetime_columns:
        parsed = _parse_datetime_series(_column_series(frame, datetime_column))
        if parsed.isna().all():
            continue
        for value_column in numeric_columns:
            if value_column == datetime_column:
                continue
            numeric = _numeric_series(_column_series(frame, value_column))
            valid = pd.DataFrame({"datetime": parsed, "value": numeric})
            valid = valid.dropna(subset=["datetime", "value"])
            if len(valid) < 2:
                continue
            try:
                valid = valid.sort_values("datetime", kind="mergesort")
            except (TypeError, ValueError):
                continue

            split_index = len(valid) // 2
            first = valid["value"].iloc[:split_index]
            second = valid["value"].iloc[split_index:]
            if first.empty or second.empty:
                continue
            first_mean = _safe_float(first.mean())
            second_mean = _safe_float(second.mean())
            if first_mean is None or second_mean is None:
                continue

            absolute_change = second_mean - first_mean
            if math.isclose(first_mean, 0.0, abs_tol=1e-12):
                percent_change: float | None = None
            else:
                percent_change = absolute_change / first_mean * 100.0
            if math.isclose(absolute_change, 0.0, abs_tol=1e-12):
                direction = "stable"
            elif absolute_change > 0:
                direction = "increasing"
            else:
                direction = "decreasing"

            key = f"{datetime_column}:{value_column}"
            trends[key] = {
                "datetime_column": datetime_column,
                "value_column": value_column,
                "direction": direction,
                "row_count": int(len(valid)),
                "split_index": int(split_index),
                "first_half_count": int(first.size),
                "second_half_count": int(second.size),
                "first_half_mean": first_mean,
                "second_half_mean": second_mean,
                "absolute_change": absolute_change,
                "percent_change": percent_change,
            }
            pairs.append((datetime_column, value_column))

    return trends, pairs


def _quality_metrics(
    frame: pd.DataFrame,
    quality: QualityReport | None,
) -> dict[str, Any]:
    row_count = len(frame)
    column_count = len(frame.columns)
    missing_cells = int(frame.isna().sum().sum())
    total_cells = row_count * column_count
    missing_pct = missing_cells / total_cells if total_cells else 0.0
    duplicate_rows = int(frame.duplicated().sum())
    duplicate_row_pct = duplicate_rows / row_count if row_count else 0.0
    completeness = 1.0 - missing_pct
    uniqueness = 1.0 - duplicate_row_pct
    quality_score = round(
        max(0.0, min(100.0, (0.7 * completeness + 0.3 * uniqueness) * 100)),
        2,
    )

    if quality is not None:
        reported_score = _safe_float(quality.quality_score)
        reported_missing_pct = _safe_float(quality.missing_pct)
        reported_duplicate_pct = _safe_float(quality.duplicate_row_pct)
        if reported_score is not None:
            quality_score = reported_score
        if reported_missing_pct is not None:
            missing_pct = reported_missing_pct
        if reported_duplicate_pct is not None:
            duplicate_row_pct = reported_duplicate_pct
        duplicate_rows = int(quality.duplicate_rows)

    return {
        "row_count": row_count,
        "column_count": column_count,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_row_pct": duplicate_row_pct,
        "quality_score": quality_score,
    }


def _dataset_summary(
    frame: pd.DataFrame,
    types: dict[str, str],
    quality: QualityReport | None,
) -> dict[str, Any]:
    metrics = _quality_metrics(frame, quality)
    column_names = [str(column) for column in frame.columns]
    groups = _column_groups(frame, types)
    return {
        "row_count": metrics["row_count"],
        "column_count": metrics["column_count"],
        "missing_cells": metrics["missing_cells"],
        "missing_pct": metrics["missing_pct"],
        "duplicate_rows": metrics["duplicate_rows"],
        "duplicate_row_pct": metrics["duplicate_row_pct"],
        "quality_score": metrics["quality_score"],
        "column_types": {name: types[name] for name in column_names},
        "numeric_columns": groups["numeric"],
        "categorical_columns": groups["categorical"],
        "datetime_columns": groups["datetime"],
        "text_columns": groups["text"],
    }


def _compute_parts(
    frame: pd.DataFrame,
    *,
    schema: SchemaResult | None,
    quality: QualityReport | None,
    max_top_values: int,
    include_plots: bool,
) -> dict[str, Any]:
    types = _logical_types(frame, schema)
    groups = _column_groups(frame, types)
    numeric_columns = groups["numeric"]
    categorical_columns = groups["categorical"]
    datetime_columns = groups["datetime"]
    trends, trend_pairs = _trends(frame, datetime_columns, numeric_columns)

    plots: dict[str, str] = {}
    if include_plots:
        for column in numeric_columns[:5]:
            key = f"numeric:{column}"
            try:
                plots[key] = plot_numeric_distribution(frame, column)
            except Exception:
                continue
        for column in categorical_columns[:5]:
            key = f"categorical:{column}"
            try:
                plots[key] = plot_categorical_counts(
                    frame, column, top_n=max_top_values
                )
            except Exception:
                continue
        plot_pairs = 0
        for datetime_column, value_column in trend_pairs:
            if plot_pairs >= 5:
                break
            key = f"trend:{datetime_column}:{value_column}"
            try:
                plots[key] = plot_datetime_trend(frame, datetime_column, value_column)
                plot_pairs += 1
            except Exception:
                continue

    return {
        "types": types,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "datetime_columns": datetime_columns,
        "text_columns": groups["text"],
        "summary": _dataset_summary(frame, types, quality),
        "numeric_summary": _numeric_summary(frame, numeric_columns),
        "categorical_summary": _categorical_summary(
            frame,
            categorical_columns,
            max_top_values=max_top_values,
        ),
        "correlations": _correlations(frame, numeric_columns),
        "outliers": _outliers(frame, numeric_columns),
        "trends": trends,
        "trend_pairs": trend_pairs,
        "plots": plots,
    }


def _summary_column_values(summary: pd.DataFrame | None, name: str = "column") -> list[str]:
    if summary is None or not isinstance(summary, pd.DataFrame) or summary.empty:
        return []
    if name not in summary.columns:
        return []
    return [str(value) for value in summary[name].tolist()]


def _findings_from_parts(
    frame: pd.DataFrame,
    *,
    quality: QualityReport | None,
    parts: dict[str, Any],
) -> list[Finding]:
    findings: list[Finding] = []
    row_count = len(frame)
    column_count = len(frame.columns)
    metrics = _quality_metrics(frame, quality)

    findings.append(
        Finding(
            id="dataset_shape",
            category="dataset",
            statement=f"Dataset contains {row_count} rows and {column_count} columns.",
            evidence={"row_count": row_count, "column_count": column_count},
        )
    )

    high_missing: list[dict[str, Any]] = []
    if quality is not None:
        for column in quality.columns:
            missing_pct = _safe_float(column.missing_pct)
            if missing_pct is not None and missing_pct >= 0.3:
                high_missing.append(
                    {
                        "column": str(column.name),
                        "missing_count": int(column.missing_count),
                        "missing_pct": missing_pct,
                    }
                )
    else:
        for column in frame.columns:
            name = str(column)
            missing_count = int(_column_series(frame, name).isna().sum())
            missing_pct = missing_count / row_count if row_count else 0.0
            if missing_pct >= 0.3:
                high_missing.append(
                    {
                        "column": name,
                        "missing_count": missing_count,
                        "missing_pct": missing_pct,
                    }
                )
    high_missing.sort(key=lambda item: (-item["missing_pct"], item["column"]))
    for item in high_missing:
        column_name = str(item["column"])
        findings.append(
            Finding(
                id=f"high_missing:{_slug(column_name)}",
                category="quality",
                statement=f"Column {column_name} has {item['missing_pct']:.1%} missing values.",
                evidence={
                    "column": column_name,
                    "missing_count": item["missing_count"],
                    "count": item["missing_count"],
                    "missing_pct": item["missing_pct"],
                    "percentage": item["missing_pct"],
                },
                severity="warning",
            )
        )

    duplicate_rows = int(metrics["duplicate_rows"])
    duplicate_row_pct = float(metrics["duplicate_row_pct"])
    if duplicate_rows > 0:
        label = "row" if duplicate_rows == 1 else "rows"
        findings.append(
            Finding(
                id="duplicate_rows",
                category="quality",
                statement=(
                    f"Dataset contains {duplicate_rows} duplicate {label} "
                    f"({duplicate_row_pct:.1%})."
                ),
                evidence={
                    "duplicate_rows": duplicate_rows,
                    "count": duplicate_rows,
                    "duplicate_row_pct": duplicate_row_pct,
                    "percentage": duplicate_row_pct,
                },
                severity="warning",
            )
        )

    quality_score = float(metrics["quality_score"])
    if quality_score < 75.0:
        findings.append(
            Finding(
                id="low_quality_score",
                category="quality",
                statement=(
                    f"Dataset quality score is {quality_score:.2f}, below the "
                    "75.00 review threshold."
                ),
                evidence={
                    "quality_score": quality_score,
                    "score": quality_score,
                    "threshold": 75.0,
                    "missing_pct": metrics["missing_pct"],
                    "duplicate_row_pct": duplicate_row_pct,
                },
                severity="warning",
            )
        )

    numeric_summary = parts.get("numeric_summary")
    if (
        isinstance(numeric_summary, pd.DataFrame)
        and not numeric_summary.empty
        and "skew" in numeric_summary.columns
    ):
        for _, row in numeric_summary.iterrows():
            skew = _safe_float(row["skew"])
            if skew is None or abs(skew) < 1.0:
                continue
            column_name = str(row["column"]) if "column" in numeric_summary.columns else ""
            count = _safe_float(row["count"]) if "count" in numeric_summary.columns else None
            findings.append(
                Finding(
                    id=f"skew:{_slug(column_name)}",
                    category="distribution",
                    statement=f"Column {column_name} has a skewed distribution (skew={skew:.2f}).",
                    evidence={
                        "column": column_name,
                        "skew": skew,
                        "absolute_skew": abs(skew),
                        "count": count,
                    },
                )
            )

    correlations = parts.get("correlations")
    if isinstance(correlations, pd.DataFrame) and not correlations.empty:
        labels = [str(label) for label in correlations.columns]
        matrix = correlations.to_numpy()
        for first_index in range(len(labels)):
            for second_index in range(first_index + 1, len(labels)):
                correlation = _safe_float(matrix[first_index, second_index])
                if correlation is None or abs(correlation) < 0.6:
                    continue
                first_column = labels[first_index]
                second_column = labels[second_index]
                findings.append(
                    Finding(
                        id=(
                            f"correlation:{_slug(first_column)}:"
                            f"{_slug(second_column)}"
                        ),
                        category="relationship",
                        statement=(
                            f"Columns {first_column} and {second_column} have a strong "
                            f"correlation (Pearson r={correlation:.2f})."
                        ),
                        evidence={
                            "columns": [first_column, second_column],
                            "column_a": first_column,
                            "column_b": second_column,
                            "correlation": correlation,
                            "absolute_correlation": abs(correlation),
                            "threshold": 0.6,
                        },
                    )
                )

    outliers = parts.get("outliers") or {}
    for column_name, values in outliers.items():
        name = str(column_name)
        converted = [_safe_float(value) for value in values]
        outlier_count = sum(value is not None for value in converted)
        if outlier_count == 0:
            continue
        lower: float | None = None
        upper: float | None = None
        try:
            numeric = _numeric_series(_column_series(frame, name)).dropna()
            lower, upper = _iqr_bounds(numeric)
        except KeyError:
            pass
        label = "value" if outlier_count == 1 else "values"
        findings.append(
            Finding(
                id=f"outliers:{_slug(name)}",
                category="distribution",
                statement=f"Column {name} contains {outlier_count} {label} outside IQR bounds.",
                evidence={
                    "column": name,
                    "count": outlier_count,
                    "outlier_count": outlier_count,
                    "method": "1.5*IQR",
                    "lower_bound": lower,
                    "upper_bound": upper,
                },
                severity="warning",
            )
        )

    categorical_columns = _summary_column_values(parts.get("categorical_summary"))
    if not categorical_columns:
        categorical_columns = [str(value) for value in parts.get("categorical_columns", [])]
    for column_name in categorical_columns:
        try:
            series = _column_series(frame, column_name)
        except KeyError:
            continue
        counts = series.dropna().astype(str).value_counts()
        if counts.empty:
            continue
        non_null_count = int(counts.sum())
        top_value = str(counts.index[0])
        top_count = int(counts.iloc[0])
        share = top_count / non_null_count if non_null_count else 0.0
        if share < 0.8:
            continue
        findings.append(
            Finding(
                id=f"dominant:{_slug(column_name)}:{_slug(top_value)}",
                category="distribution",
                statement=(
                    f"Column {column_name} is dominated by '{_display(top_value)}' "
                    f"({share:.1%} of non-null values)."
                ),
                evidence={
                    "column": column_name,
                    "value": top_value,
                    "count": top_count,
                    "non_null_count": non_null_count,
                    "null_count": int(series.isna().sum()),
                    "share": share,
                    "percentage": share,
                },
            )
        )

    trends = parts.get("trends") or {}
    for key, trend in trends.items():
        if not isinstance(trend, dict):
            continue
        direction = str(trend.get("direction", "stable"))
        if direction not in {"increasing", "decreasing"}:
            continue
        first_mean = _safe_float(trend.get("first_half_mean"))
        second_mean = _safe_float(trend.get("second_half_mean"))
        percent_change = _safe_float(trend.get("percent_change"))
        if first_mean is None or second_mean is None:
            continue
        meaningful = False
        if percent_change is not None and abs(percent_change) >= 10.0:
            meaningful = True
        elif percent_change is None and not math.isclose(
            first_mean, second_mean, abs_tol=1e-12
        ):
            meaningful = True
        if not meaningful:
            continue
        datetime_column = str(
            trend.get("datetime_column") or str(key).split(":", 1)[0]
        )
        value_column = str(
            trend.get("value_column") or str(key).split(":", 1)[-1]
        )
        verb = "increased" if direction == "increasing" else "decreased"
        change_text = "" if percent_change is None else f" ({percent_change:.1f}%)"
        evidence = _json_safe(dict(trend))
        evidence["meaningful_change_threshold_pct"] = 10.0
        findings.append(
            Finding(
                id=f"trend:{_slug(datetime_column)}:{_slug(value_column)}",
                category="trend",
                statement=(
                    f"{datetime_column} to {value_column} {verb} from first-half mean "
                    f"{first_mean:.4g} to second-half mean {second_mean:.4g}{change_text}."
                ),
                evidence=evidence,
            )
        )

    return findings


def run_eda(
    frame: pd.DataFrame,
    *,
    schema: SchemaResult | None = None,
    quality: QualityReport | None = None,
    max_top_values: int = 10,
) -> EDAResult:
    """Compute deterministic, dataset-agnostic exploratory analysis."""
    parts = _compute_parts(
        frame,
        schema=schema,
        quality=quality,
        max_top_values=max_top_values,
        include_plots=True,
    )
    findings = _findings_from_parts(frame, quality=quality, parts=parts)
    return EDAResult(
        summary=parts["summary"],
        numeric_summary=parts["numeric_summary"],
        categorical_summary=parts["categorical_summary"],
        correlations=parts["correlations"],
        outliers=parts["outliers"],
        trends=parts["trends"],
        findings=findings,
        plots=parts["plots"],
    )


def build_findings(
    frame: pd.DataFrame,
    *,
    schema: SchemaResult | None = None,
    quality: QualityReport | None = None,
    eda: EDAResult | None = None,
) -> list[Finding]:
    """Build deterministic findings from computed EDA artifacts."""
    if eda is None:
        parts = _compute_parts(
            frame,
            schema=schema,
            quality=quality,
            max_top_values=10,
            include_plots=False,
        )
    else:
        parts = {
            "numeric_summary": eda.numeric_summary,
            "categorical_summary": eda.categorical_summary,
            "correlations": eda.correlations,
            "outliers": eda.outliers,
            "trends": eda.trends,
            "categorical_columns": _summary_column_values(eda.categorical_summary),
        }
    return _findings_from_parts(frame, quality=quality, parts=parts)
