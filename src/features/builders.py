from collections.abc import Mapping, Sequence

import pandas as pd


def ensure_datetime_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Return a copy with selected columns parsed as datetimes."""
    result = frame.copy()
    for column in columns:
        if column in result.columns:
            result[column] = pd.to_datetime(result[column], errors="coerce", format="mixed")
    return result


def filter_time_window(
    frame: pd.DataFrame,
    *,
    column: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    include_start: bool = True,
    include_end: bool = False,
) -> pd.DataFrame:
    """Filter rows to a half-open or closed time window."""
    timestamps = pd.to_datetime(frame[column], errors="coerce", format="mixed")
    start_mask = timestamps >= start if include_start else timestamps > start
    end_mask = timestamps <= end if include_end else timestamps < end
    return frame.loc[start_mask & end_mask].reset_index(drop=True)


def aggregate_by(
    frame: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    aggregations: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Aggregate columns by group and flatten the resulting column names."""
    grouped = frame.groupby(list(group_columns), dropna=False).agg(dict(aggregations))
    grouped.columns = [f"{column}_{operation}" for column, operation in grouped.columns]
    return grouped.reset_index()


def recency_days(series: pd.Series, *, cutoff: pd.Timestamp) -> float | None:
    """Return days from the latest non-null timestamp to the cutoff."""
    parsed = pd.to_datetime(series.dropna(), errors="coerce", format="mixed")
    if parsed.empty:
        return None
    return float((cutoff - parsed.max()).total_seconds() / 86400)


def group_recency_days(
    frame: pd.DataFrame,
    *,
    group_column: str,
    timestamp_column: str,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Compute recency days for every group using only timestamps in the frame."""
    parsed = ensure_datetime_columns(frame, (timestamp_column,))
    latest = parsed.groupby(group_column, dropna=False)[timestamp_column].max()
    result = ((cutoff - latest).dt.total_seconds() / 86400).rename("recency_days")
    return result.reset_index()


def lag_features(
    series: pd.Series,
    *,
    lags: Sequence[int] = (1, 7),
    rolling_windows: Sequence[int] = (7,),
) -> pd.DataFrame:
    """Create past-only lag and rolling features for a time series."""
    values = pd.Series(series).reset_index(drop=True)
    result = pd.DataFrame({"value": values})
    for lag in lags:
        result[f"lag_{lag}"] = values.shift(lag)
    for window in rolling_windows:
        result[f"rolling_mean_{window}"] = values.shift(1).rolling(window, min_periods=1).mean()
    return result


def calendar_features(values: pd.Series | pd.DatetimeIndex, *, column: str = "date") -> pd.DataFrame:
    """Create calendar features from a datetime series."""
    timestamps = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce", format="mixed"))
    return pd.DataFrame(
        {
            column: timestamps,
            "hour": timestamps.hour,
            "day_of_week": timestamps.dayofweek,
            "day_of_month": timestamps.day,
            "month": timestamps.month,
            "week_of_year": timestamps.isocalendar().week.to_numpy(),
            "is_weekend": timestamps.dayofweek >= 5,
        }
    )
