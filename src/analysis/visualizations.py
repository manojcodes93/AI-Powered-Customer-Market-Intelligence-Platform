import pandas as pd
import plotly.graph_objects as go


def _require_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame.columns:
        raise KeyError(column)


def _numeric_values(series: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(series, errors="coerce").astype(float).dropna()
    except (TypeError, ValueError):
        return pd.Series(dtype=float)


def _datetime_values(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        try:
            return pd.to_datetime(series, errors="coerce")
        except (TypeError, ValueError, OverflowError):
            return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")


def plot_numeric_distribution(frame: pd.DataFrame, column: str) -> str:
    """Return Plotly JSON for the distribution of one numeric column."""
    _require_column(frame, column)
    values = _numeric_values(frame[column])
    figure = go.Figure(data=[go.Histogram(x=values.tolist())])
    figure.update_layout(
        title=f"Distribution of {column}",
        xaxis_title=str(column),
        yaxis_title="Count",
    )
    return figure.to_json()


def plot_categorical_counts(
    frame: pd.DataFrame,
    column: str,
    *,
    top_n: int = 10,
) -> str:
    """Return Plotly JSON for the most common values in one column."""
    _require_column(frame, column)
    limit = max(0, int(top_n))
    counts = frame[column].dropna().astype(str).value_counts().head(limit)
    figure = go.Figure(
        data=[
            go.Bar(
                x=[str(value) for value in counts.index],
                y=[int(count) for count in counts.values],
            )
        ]
    )
    figure.update_layout(
        title=f"Top values in {column}",
        xaxis_title=str(column),
        yaxis_title="Count",
    )
    return figure.to_json()


def plot_datetime_trend(
    frame: pd.DataFrame,
    datetime_column: str,
    value_column: str,
) -> str:
    """Return Plotly JSON for one numeric series ordered by datetime."""
    _require_column(frame, datetime_column)
    _require_column(frame, value_column)
    parsed = _datetime_values(frame[datetime_column])
    numeric = _numeric_values(frame[value_column])
    valid = pd.DataFrame({"datetime": parsed, "value": numeric})
    valid = valid.dropna(subset=["datetime", "value"])
    if len(valid) > 1:
        try:
            valid = valid.sort_values("datetime", kind="mergesort")
        except (TypeError, ValueError):
            pass
    figure = go.Figure(
        data=[
            go.Scatter(
                x=valid["datetime"].tolist(),
                y=valid["value"].tolist(),
                mode="lines+markers",
            )
        ]
    )
    figure.update_layout(
        title=f"{value_column} over {datetime_column}",
        xaxis_title=str(datetime_column),
        yaxis_title=str(value_column),
    )
    return figure.to_json()
