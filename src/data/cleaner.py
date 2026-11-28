from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CleaningReport:
    """Summary of generic cleaning actions applied to a DataFrame."""

    rows_before: int
    rows_after: int
    dropped_duplicate_rows: int
    dropped_all_null_columns: int
    renamed_columns: dict[str, str] = field(default_factory=dict)


def clean_dataframe(
    frame: pd.DataFrame,
    *,
    normalize_column_names: bool = True,
    drop_duplicate_rows: bool = True,
    drop_all_null_columns: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply domain-independent cleaning steps to a DataFrame."""
    cleaned = frame.copy()
    rows_before = len(cleaned)
    renamed: dict[str, str] = {}

    if normalize_column_names:
        mapping = {column: str(column).strip() for column in cleaned.columns}
        renamed = {old: new for old, new in mapping.items() if old != new}
        cleaned.columns = [mapping[column] for column in cleaned.columns]

    dropped_all_null = 0
    if drop_all_null_columns:
        all_null = [
            cleaned.columns[index]
            for index in range(len(cleaned.columns))
            if cleaned.iloc[:, index].isna().all()
        ]
        dropped_all_null = len(all_null)
        cleaned = cleaned.drop(columns=all_null)

    if drop_duplicate_rows:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    report = CleaningReport(
        rows_before=rows_before,
        rows_after=len(cleaned),
        dropped_duplicate_rows=rows_before - len(cleaned),
        dropped_all_null_columns=dropped_all_null,
        renamed_columns=renamed,
    )
    return cleaned, report
