from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd


@dataclass
class ColumnProfile:
    """Structural profile for one column."""

    name: str
    dtype: str
    semantic_type: str
    non_null_count: int
    null_count: int
    null_percentage: float
    unique_count: int
    date_min: str | None = None
    date_max: str | None = None


@dataclass
class DatasetProfile:
    """Structural profile for one dataset."""

    name: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the profile."""
        return asdict(self)


def _classify_column(series: pd.Series, date_threshold: float) -> tuple[str, str | None, str | None]:
    non_null = series.dropna()
    if pd.api.types.is_bool_dtype(series):
        return "boolean", None, None
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime", str(non_null.min()), str(non_null.max())
    if pd.api.types.is_numeric_dtype(series):
        return "numeric", None, None

    if not non_null.empty:
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
        parsed_count = int(parsed.notna().sum())
        if parsed_count / len(non_null) >= date_threshold:
            return "datetime", str(parsed.min()), str(parsed.max())

    unique_ratio = series.nunique(dropna=True) / len(non_null) if not non_null.empty else 0.0
    if unique_ratio <= 0.05:
        return "categorical", None, None
    return "text", None, None


def profile_dataframe(
    frame: pd.DataFrame,
    *,
    name: str = "dataset",
    date_threshold: float = 0.9,
) -> DatasetProfile:
    """Build a generic structural profile without domain-specific rules."""
    columns: list[ColumnProfile] = []
    row_count = len(frame)
    null_divisor = row_count if row_count else 1

    for index, column in enumerate(frame.columns):
        series = frame.iloc[:, index]
        null_count = int(series.isna().sum())
        semantic_type, date_min, date_max = _classify_column(series, date_threshold)
        columns.append(
            ColumnProfile(
                name=str(column),
                dtype=str(series.dtype),
                semantic_type=semantic_type,
                non_null_count=row_count - null_count,
                null_count=null_count,
                null_percentage=round(null_count / null_divisor * 100, 2),
                unique_count=int(series.nunique(dropna=True)),
                date_min=date_min,
                date_max=date_max,
            )
        )

    return DatasetProfile(
        name=name,
        row_count=row_count,
        column_count=len(frame.columns),
        columns=columns,
    )


def merge_profiles(
    profiles: Sequence[DatasetProfile],
    *,
    name: str = "dataset_collection",
) -> DatasetProfile:
    """Combine column profiles from several tables into one union profile."""
    merged: dict[str, ColumnProfile] = {}
    for profile in profiles:
        for column in profile.columns:
            current = merged.get(column.name)
            if current is None or column.unique_count > current.unique_count:
                merged[column.name] = column

    columns = [merged[column_name] for column_name in sorted(merged)]
    return DatasetProfile(
        name=name,
        row_count=sum(profile.row_count for profile in profiles),
        column_count=len(columns),
        columns=columns,
    )
