from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .loader import load_csv


@dataclass
class ValidationResult:
    """Outcome of structural validation for one dataset."""

    name: str
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_dataframe(
    frame: pd.DataFrame,
    *,
    name: str = "dataset",
    required_columns: Iterable[str] | None = None,
    min_rows: int = 1,
) -> ValidationResult:
    """Check generic structural quality rules without domain assumptions."""
    errors: list[str] = []
    warnings: list[str] = []

    if len(frame) == 0:
        errors.append("DataFrame has no rows.")
    if len(frame.columns) == 0:
        errors.append("DataFrame has no columns.")
    if len(frame) < min_rows:
        errors.append(f"Expected at least {min_rows} rows; found {len(frame)}.")

    duplicate_columns = frame.columns[frame.columns.duplicated()].tolist()
    if duplicate_columns:
        errors.append(f"Duplicate column names: {', '.join(map(str, duplicate_columns))}.")

    if required_columns:
        missing = [column for column in required_columns if column not in frame.columns]
        if missing:
            errors.append(f"Missing required columns: {', '.join(missing)}.")

    all_null = [
        str(frame.columns[index])
        for index in range(len(frame.columns))
        if frame.iloc[:, index].isna().all()
    ]
    if all_null:
        warnings.append(f"All-null columns: {', '.join(all_null)}.")

    return ValidationResult(name=name, is_valid=not errors, errors=errors, warnings=warnings)


def validate_csv(
    path: str | Path,
    *,
    required_columns: Iterable[str] | None = None,
    min_rows: int = 1,
) -> ValidationResult:
    """Load a CSV and validate its generic structure."""
    csv_path = Path(path)
    frame = load_csv(csv_path)
    return validate_dataframe(
        frame,
        name=csv_path.stem,
        required_columns=required_columns,
        min_rows=min_rows,
    )
