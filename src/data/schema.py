import re
from dataclasses import dataclass

import pandas as pd

from .roles import RoleInference, SemanticRole, infer_roles

LogicalType = str


@dataclass(frozen=True)
class ColumnSchema:
    """Inferred type and role metadata for one column."""

    name: str
    original_name: str
    pandas_dtype: str
    logical_type: LogicalType
    inferred_role: SemanticRole
    confidence: float
    evidence: tuple[str, ...]


@dataclass
class SchemaResult:
    """Schema-level output for one dataset."""

    columns: list[ColumnSchema]
    roles: RoleInference
    column_mapping: dict[str, str]

    @property
    def target_candidates(self) -> list[str]:
        return self.roles.target_candidates

    @property
    def feature_candidates(self) -> list[str]:
        return self.roles.feature_candidates


def normalize_column_name(name: str) -> str:
    """Convert a raw column name into a stable snake_case name."""
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip()).strip("_")
    return normalized.lower() or "column"


def normalize_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Normalize column names while returning the original-name mapping."""
    cleaned = frame.copy()
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for original in cleaned.columns:
        base = normalize_column_name(str(original))
        candidate = base
        index = 2
        while candidate in used:
            candidate = f"{base}_{index}"
            index += 1
        mapping[str(original)] = candidate
        used.add(candidate)
    cleaned.columns = [mapping[str(column)] for column in cleaned.columns]
    return cleaned, mapping


def _logical_type(series: pd.Series, role: SemanticRole) -> LogicalType:
    if pd.api.types.is_datetime64_any_dtype(series) or role == "datetime":
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    non_null = series.dropna()
    if non_null.empty:
        return "unknown"

    sample = non_null.astype(str).head(200)
    numeric_ratio = float(pd.to_numeric(sample, errors="coerce").notna().mean())
    if numeric_ratio >= 0.9:
        return "numeric"

    values = {value.strip().lower() for value in sample.unique() if value.strip()}
    if values <= {"0", "1", "true", "false", "yes", "no", "y", "n"}:
        return "boolean"
    if role == "text":
        return "text"
    unique_ratio = int(series.nunique(dropna=True)) / max(int(series.notna().sum()), 1)
    if unique_ratio <= 0.5:
        return "categorical"
    return "text" if float(sample.str.len().mean()) >= 40 else "unknown"


def _evidence(series: pd.Series, logical_type: LogicalType) -> tuple[str, ...]:
    details = [f"dtype={series.dtype}", f"non_null={int(series.notna().sum())}"]
    details.append(f"unique={int(series.nunique(dropna=True))}")
    details.append(f"type={logical_type}")
    return tuple(details)


def infer_schema(frame: pd.DataFrame) -> SchemaResult:
    """Infer column types and semantic roles without domain-specific rules."""
    roles = infer_roles(frame)
    columns: list[ColumnSchema] = []
    for column in frame.columns:
        suggestion = next(item for item in roles.suggestions if item.column == str(column))
        logical_type = _logical_type(frame[column], suggestion.role)
        columns.append(
            ColumnSchema(
                name=str(column),
                original_name=str(column),
                pandas_dtype=str(frame[column].dtype),
                logical_type=logical_type,
                inferred_role=suggestion.role,
                confidence=suggestion.confidence,
                evidence=_evidence(frame[column], logical_type),
            )
        )

    _, mapping = normalize_columns(frame)
    return SchemaResult(columns=columns, roles=roles, column_mapping=mapping)
