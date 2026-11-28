from dataclasses import dataclass

import pandas as pd

from src.core.profiling import DatasetProfile, profile_dataframe


@dataclass
class EdaSummary:
    """Generic statistical summaries grouped by inferred column type."""

    name: str
    row_count: int
    column_count: int
    numeric: pd.DataFrame
    categorical: pd.DataFrame
    datetime: pd.DataFrame
    text: pd.DataFrame
    missing: pd.DataFrame
    columns_by_type: dict[str, tuple[str, ...]]


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def summarize_numeric(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Summarize numeric columns with standard descriptive statistics."""
    rows: list[dict[str, object]] = []
    for column in columns:
        series = frame[column]
        rows.append(
            {
                "column": column,
                "count": int(series.count()),
                "null_count": int(series.isna().sum()),
                "mean": _safe_float(series.mean()),
                "std": _safe_float(series.std()),
                "min": _safe_float(series.min()),
                "q25": _safe_float(series.quantile(0.25)),
                "median": _safe_float(series.median()),
                "q75": _safe_float(series.quantile(0.75)),
                "max": _safe_float(series.max()),
            }
        )
    return pd.DataFrame(rows)


def summarize_categorical(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    top_n: int = 5,
) -> pd.DataFrame:
    """Summarize categorical columns with counts and common values."""
    rows: list[dict[str, object]] = []
    for column in columns:
        series = frame[column]
        counts = series.dropna().astype(str).value_counts().head(top_n)
        top_values = ", ".join(f"{value} ({count})" for value, count in counts.items())
        rows.append(
            {
                "column": column,
                "unique_count": int(series.nunique(dropna=True)),
                "null_count": int(series.isna().sum()),
                "top_values": top_values,
            }
        )
    return pd.DataFrame(rows)


def summarize_datetime(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Summarize datetime-like columns with ranges and cardinality."""
    rows: list[dict[str, object]] = []
    for column in columns:
        series = frame[column]
        non_null = series.dropna()
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed") if not non_null.empty else non_null
        rows.append(
            {
                "column": column,
                "count": int(non_null.size),
                "null_count": int(series.isna().sum()),
                "unique_count": int(series.nunique(dropna=True)),
                "min": None if parsed.empty else str(parsed.min()),
                "max": None if parsed.empty else str(parsed.max()),
            }
        )
    return pd.DataFrame(rows)


def summarize_text(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Summarize free-text columns with length and word-count statistics."""
    rows: list[dict[str, object]] = []
    for column in columns:
        series = frame[column]
        values = series.dropna().astype(str)
        character_lengths = values.str.len()
        word_counts = values.str.split().str.len()
        rows.append(
            {
                "column": column,
                "non_empty_count": int(values.size),
                "null_count": int(series.isna().sum()),
                "unique_count": int(values.nunique()),
                "mean_characters": _safe_float(character_lengths.mean()),
                "median_characters": _safe_float(character_lengths.median()),
                "max_characters": int(character_lengths.max()) if not character_lengths.empty else 0,
                "mean_words": _safe_float(word_counts.mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing values for every column."""
    divisor = len(frame) if len(frame) else 1
    rows: list[dict[str, object]] = []
    for index in range(len(frame.columns)):
        column = str(frame.columns[index])
        null_count = int(frame.iloc[:, index].isna().sum())
        rows.append(
            {
                "column": column,
                "null_count": null_count,
                "null_percentage": round(null_count / divisor * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def build_eda_summary(
    frame: pd.DataFrame,
    *,
    name: str = "dataset",
    date_threshold: float = 0.9,
    top_n: int = 5,
) -> EdaSummary:
    """Build all generic EDA summaries for one DataFrame."""
    profile: DatasetProfile = profile_dataframe(frame, name=name, date_threshold=date_threshold)
    semantic = {column.name: column.semantic_type for column in profile.columns}
    columns_by_type = {
        "numeric": tuple(name for name, kind in semantic.items() if kind == "numeric"),
        "datetime": tuple(name for name, kind in semantic.items() if kind == "datetime"),
        "categorical": tuple(
            name for name, kind in semantic.items() if kind in {"categorical", "boolean"}
        ),
        "text": tuple(name for name, kind in semantic.items() if kind == "text"),
    }

    return EdaSummary(
        name=name,
        row_count=len(frame),
        column_count=len(frame.columns),
        numeric=summarize_numeric(frame, columns_by_type["numeric"]),
        categorical=summarize_categorical(frame, columns_by_type["categorical"], top_n=top_n),
        datetime=summarize_datetime(frame, columns_by_type["datetime"]),
        text=summarize_text(frame, columns_by_type["text"]),
        missing=summarize_missing(frame),
        columns_by_type=columns_by_type,
    )
