from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .schema import SchemaResult


@dataclass
class ColumnQuality:
    """Computed quality measurements for one column."""

    name: str
    logical_type: str
    missing_count: int
    missing_pct: float
    unique_count: int
    duplicate_values: int
    outlier_count: int
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "logical_type": self.logical_type,
            "missing_count": self.missing_count,
            "missing_pct": self.missing_pct,
            "unique_count": self.unique_count,
            "duplicate_values": self.duplicate_values,
            "outlier_count": self.outlier_count,
            "issues": self.issues,
        }


@dataclass
class QualityReport:
    """Dataset-level data quality assessment."""

    row_count: int
    column_count: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    duplicate_row_pct: float
    quality_score: float
    columns: list[ColumnQuality]
    issues: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "missing_cells": self.missing_cells,
            "missing_pct": self.missing_pct,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_row_pct": self.duplicate_row_pct,
            "quality_score": self.quality_score,
            "columns": [column.to_dict() for column in self.columns],
            "issues": self.issues,
        }


def _outlier_count(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return 0
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return 0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((numeric < lower) | (numeric > upper)).sum())


def assess_quality(frame: pd.DataFrame, schema: SchemaResult | None = None) -> QualityReport:
    """Compute deterministic completeness, duplication, and consistency measures."""
    type_map = {column.name: column.logical_type for column in schema.columns} if schema else {}
    total_cells = len(frame) * len(frame.columns)
    missing_cells = int(frame.isna().sum().sum())
    duplicate_rows = int(frame.duplicated().sum())
    columns: list[ColumnQuality] = []
    issues: list[str] = []

    for column in frame.columns:
        series = frame[column]
        name = str(column)
        missing_count = int(series.isna().sum())
        missing_pct = missing_count / len(frame) if len(frame) else 0.0
        unique_count = int(series.nunique(dropna=True))
        duplicate_values = max(int(series.notna().sum()) - unique_count, 0)
        logical_type = type_map.get(name, "unknown")
        outlier_count = _outlier_count(series) if logical_type == "numeric" else 0
        column_issues: list[str] = []

        if missing_pct >= 0.3:
            column_issues.append("high_missing")
            issues.append(f"{name}: {missing_pct:.1%} missing values")
        if duplicate_values > 0 and logical_type in {"categorical", "text", "unknown"}:
            column_issues.append("duplicate_values")
        if outlier_count > 0:
            column_issues.append("outliers")
        if logical_type == "unknown" and series.dropna().astype(str).str.strip().ne("").any():
            sample = series.dropna().astype(str).head(200)
            parsed = pd.to_numeric(sample, errors="coerce")
            if 0 < float(parsed.notna().mean()) < 0.9:
                column_issues.append("mixed_numeric_values")
                issues.append(f"{name}: mixed numeric and non-numeric values")

        columns.append(
            ColumnQuality(
                name=name,
                logical_type=logical_type,
                missing_count=missing_count,
                missing_pct=round(missing_pct, 4),
                unique_count=unique_count,
                duplicate_values=duplicate_values,
                outlier_count=outlier_count,
                issues=column_issues,
            )
        )

    if duplicate_rows:
        issues.append(f"{duplicate_rows} duplicate rows")

    completeness = 1 - (missing_cells / total_cells if total_cells else 0)
    uniqueness = 1 - (duplicate_rows / len(frame) if len(frame) else 0)
    issue_penalty = min(len([item for item in issues if "mixed" in item]) * 0.05, 0.2)
    quality_score = round(max(0.0, min(100.0, (0.7 * completeness + 0.3 * uniqueness - issue_penalty) * 100)), 2)

    return QualityReport(
        row_count=len(frame),
        column_count=len(frame.columns),
        missing_cells=missing_cells,
        missing_pct=round(missing_cells / total_cells if total_cells else 0.0, 4),
        duplicate_rows=duplicate_rows,
        duplicate_row_pct=round(duplicate_rows / len(frame) if len(frame) else 0.0, 4),
        quality_score=quality_score,
        columns=columns,
        issues=issues,
    )


def compare_quality(before: QualityReport, after: QualityReport) -> dict[str, Any]:
    """Return before/after quality deltas for cleaning reports."""
    return {
        "rows_before": before.row_count,
        "rows_after": after.row_count,
        "columns_before": before.column_count,
        "columns_after": after.column_count,
        "missing_cells_before": before.missing_cells,
        "missing_cells_after": after.missing_cells,
        "duplicate_rows_before": before.duplicate_rows,
        "duplicate_rows_after": after.duplicate_rows,
        "quality_score_before": before.quality_score,
        "quality_score_after": after.quality_score,
        "quality_score_delta": round(after.quality_score - before.quality_score, 2),
    }
