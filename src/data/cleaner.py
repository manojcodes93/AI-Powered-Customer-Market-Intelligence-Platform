from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CleaningReport:
    """Summary of generic cleaning actions applied to a DataFrame."""

    rows_before: int
    rows_after: int
    dropped_duplicate_rows: int
    dropped_all_null_columns: int
    dropped_empty_rows: int = 0
    dropped_invalid_rows: int = 0
    trimmed_cells: int = 0
    blank_to_null_cells: int = 0
    coerced_numeric_columns: dict[str, int] = field(default_factory=dict)
    parsed_date_columns: dict[str, int] = field(default_factory=dict)
    renamed_columns: dict[str, str] = field(default_factory=dict)
    domain_actions: dict[str, object] = field(default_factory=dict)


def _remap_columns(columns: Sequence[str], mapping: dict[str, str]) -> tuple[str, ...]:
    return tuple(mapping.get(column, column) for column in columns)


def _normalize_text(
    frame: pd.DataFrame,
    *,
    trim_string_values: bool,
    blank_strings_to_null: bool,
) -> tuple[int, int]:
    trimmed = 0
    blanked = 0
    for index in range(len(frame.columns)):
        series = frame.iloc[:, index]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue

        trim_mask = series.map(lambda value: isinstance(value, str) and value != value.strip())
        trimmed += int(trim_mask.sum())
        updated = series.map(lambda value: value.strip() if isinstance(value, str) else value)

        if blank_strings_to_null:
            blank_mask = updated.map(lambda value: isinstance(value, str) and value == "")
            blanked += int(blank_mask.sum())
            updated = updated.mask(blank_mask, pd.NA)

        frame.iloc[:, index] = updated
    return trimmed, blanked


def _coerce_numeric(frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, int]:
    changes: dict[str, int] = {}
    for column in columns:
        if column not in frame.columns:
            continue
        before = int(frame[column].isna().sum())
        converted = pd.to_numeric(frame[column], errors="coerce")
        after = int(converted.isna().sum())
        frame[column] = converted
        if after > before:
            changes[column] = after - before
    return changes


def _parse_dates(frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, int]:
    changes: dict[str, int] = {}
    for column in columns:
        if column not in frame.columns:
            continue
        before = int(frame[column].isna().sum())
        converted = pd.to_datetime(frame[column], errors="coerce", format="mixed")
        after = int(converted.isna().sum())
        frame[column] = converted
        if after > before:
            changes[column] = after - before
    return changes


def clean_dataframe(
    frame: pd.DataFrame,
    *,
    normalize_column_names: bool = True,
    drop_duplicate_rows: bool = True,
    drop_all_null_columns: bool = True,
    trim_string_values: bool = True,
    blank_strings_to_null: bool = True,
    numeric_columns: Sequence[str] = (),
    date_columns: Sequence[str] = (),
    required_columns: Sequence[str] = (),
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply domain-independent cleaning steps to a DataFrame."""
    cleaned = frame.copy()
    rows_before = len(cleaned)
    renamed: dict[str, str] = {}

    if normalize_column_names:
        mapping = {column: str(column).strip() for column in cleaned.columns}
        renamed = {old: new for old, new in mapping.items() if old != new}
        cleaned.columns = [mapping[column] for column in cleaned.columns]

    numeric_columns = _remap_columns(numeric_columns, renamed)
    date_columns = _remap_columns(date_columns, renamed)
    required_columns = _remap_columns(required_columns, renamed)

    trimmed, blanked = _normalize_text(
        cleaned,
        trim_string_values=trim_string_values,
        blank_strings_to_null=blank_strings_to_null,
    )
    coerced_numeric = _coerce_numeric(cleaned, numeric_columns)
    parsed_dates = _parse_dates(cleaned, date_columns)

    dropped_all_null = 0
    if drop_all_null_columns:
        all_null = [
            cleaned.columns[index]
            for index in range(len(cleaned.columns))
            if cleaned.iloc[:, index].isna().all()
        ]
        dropped_all_null = len(all_null)
        cleaned = cleaned.drop(columns=all_null)

    empty_mask = cleaned.isna().all(axis=1)
    dropped_empty_rows = int(empty_mask.sum())
    cleaned = cleaned.loc[~empty_mask].reset_index(drop=True)

    usable_required = [column for column in required_columns if column in cleaned.columns]
    dropped_invalid_rows = 0
    if usable_required:
        invalid_mask = cleaned[usable_required].isna().any(axis=1)
        dropped_invalid_rows = int(invalid_mask.sum())
        cleaned = cleaned.loc[~invalid_mask].reset_index(drop=True)

    dropped_duplicates = 0
    if drop_duplicate_rows:
        before_deduplication = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        dropped_duplicates = before_deduplication - len(cleaned)

    report = CleaningReport(
        rows_before=rows_before,
        rows_after=len(cleaned),
        dropped_duplicate_rows=dropped_duplicates,
        dropped_all_null_columns=dropped_all_null,
        dropped_empty_rows=dropped_empty_rows,
        dropped_invalid_rows=dropped_invalid_rows,
        trimmed_cells=trimmed,
        blank_to_null_cells=blanked,
        coerced_numeric_columns=coerced_numeric,
        parsed_date_columns=parsed_dates,
        renamed_columns=renamed,
    )
    return cleaned, report
