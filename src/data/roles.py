import re
from dataclasses import dataclass
from typing import Literal

import pandas as pd

SemanticRole = Literal["identifier", "target", "feature", "datetime", "text", "unknown"]


@dataclass(frozen=True)
class RoleSuggestion:
    """A role inferred from column name and data characteristics."""

    column: str
    role: SemanticRole
    confidence: float
    reason: str
    requires_confirmation: bool


@dataclass
class RoleInference:
    """Role suggestions that still require owner confirmation where ambiguous."""

    suggestions: list[RoleSuggestion]
    assignments: dict[str, SemanticRole]
    target_candidates: list[str]
    feature_candidates: list[str]
    datetime_candidates: list[str]
    text_candidates: list[str]

    @property
    def requires_target_confirmation(self) -> bool:
        return bool(self.target_candidates)


@dataclass(frozen=True)
class ConfirmedRoles:
    """Owner-confirmed roles for a dataset."""

    target: str | None
    features: tuple[str, ...]
    datetime_column: str | None
    text_columns: tuple[str, ...]
    assignments: dict[str, SemanticRole]


TARGET_HINTS = (
    "target",
    "label",
    "outcome",
    "class",
    "churn",
    "default",
    "fraud",
    "result",
    "status",
    "score",
)
ID_HINTS = ("id", "code", "key", "uuid", "identifier")
DATETIME_HINTS = ("date", "time", "timestamp", "created", "updated")
TEXT_HINTS = ("text", "description", "review", "comment", "message", "title", "body")


def _column_name_hints(name: str, hints: tuple[str, ...]) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return any(hint == normalized or normalized.endswith(f"_{hint}") for hint in hints)


def _is_datetime_like(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    if not sample.str.contains(r"[/-]|\d{4}-\d{1,2}|[A-Za-z]{3}", regex=True).any():
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _is_numeric_like(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    converted = pd.to_numeric(sample, errors="coerce")
    return float(converted.notna().mean()) >= 0.9


def _is_boolean_like(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    values = {
        str(value).strip().lower()
        for value in series.dropna().unique()
        if str(value).strip() != ""
    }
    return bool(values) and values <= {"0", "1", "true", "false", "yes", "no", "y", "n"}


def _is_text_like(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    average_length = float(sample.str.len().mean())
    average_words = float(sample.str.split().str.len().mean())
    return average_length >= 40 or average_words >= 5


def infer_roles(frame: pd.DataFrame) -> RoleInference:
    """Infer semantic roles using deterministic name and value heuristics."""
    suggestions: list[RoleSuggestion] = []
    target_candidates: list[tuple[str, float]] = []
    feature_candidates: list[str] = []
    datetime_candidates: list[str] = []
    text_candidates: list[str] = []
    assignments: dict[str, SemanticRole] = {}

    for column in frame.columns:
        series = frame[column]
        name = str(column)
        non_null = int(series.notna().sum())
        unique_count = int(series.nunique(dropna=True))
        unique_ratio = unique_count / non_null if non_null else 0.0

        is_datetime = _is_datetime_like(series)
        is_boolean = _is_boolean_like(series)
        is_numeric = _is_numeric_like(series)
        name_suggests_text = _column_name_hints(name, TEXT_HINTS)
        is_text = name_suggests_text or _is_text_like(series)
        is_identifier = _column_name_hints(name, ID_HINTS) or (
            unique_ratio >= 0.95
            and not is_numeric
            and not is_datetime
            and not is_boolean
            and not is_text
        )
        name_suggests_target = _column_name_hints(name, TARGET_HINTS)

        if is_datetime:
            role: SemanticRole = "datetime"
            confidence = 0.95 if _column_name_hints(name, DATETIME_HINTS) else 0.8
            reason = "values parse as datetimes"
            datetime_candidates.append(name)
        elif is_text and not is_identifier:
            role = "text"
            confidence = 0.88 if _column_name_hints(name, TEXT_HINTS) else 0.72
            reason = "long free-form string values"
            text_candidates.append(name)
        elif is_identifier:
            role = "identifier"
            confidence = 0.92 if _column_name_hints(name, ID_HINTS) else 0.7
            reason = "mostly unique values or identifier-like column name"
        elif unique_ratio <= 0.05 and not is_numeric:
            role = "unknown"
            confidence = 0.6
            reason = "nearly constant column"
        else:
            role = "feature"
            confidence = 0.78 if is_numeric or is_boolean else 0.62
            reason = "usable as an analytical or model input"
            feature_candidates.append(name)

        if name_suggests_target and role in {"feature", "unknown"}:
            target_confidence = 0.78 if unique_ratio <= 0.5 else 0.58
            target_candidates.append((name, target_confidence))
            reason = f"{reason}; target-like column name"
        elif role in {"feature", "unknown"} and 0.01 < unique_ratio <= 0.2:
            target_candidates.append((name, 0.45))
            reason = f"{reason}; low-cardinality value may be a label"

        requires_confirmation = role != "identifier" and (
            name_suggests_target or unique_ratio <= 0.2 or role in {"datetime", "text"}
        )
        suggestions.append(
            RoleSuggestion(
                column=name,
                role=role,
                confidence=round(confidence, 2),
                reason=reason,
                requires_confirmation=requires_confirmation,
            )
        )
        assignments[name] = role

    ranked_targets = sorted(target_candidates, key=lambda item: (-item[1], item[0]))
    return RoleInference(
        suggestions=suggestions,
        assignments=assignments,
        target_candidates=[column for column, _ in ranked_targets],
        feature_candidates=feature_candidates,
        datetime_candidates=datetime_candidates,
        text_candidates=text_candidates,
    )


def confirm_roles(
    inference: RoleInference,
    *,
    target: str | None = None,
    features: list[str] | None = None,
    datetime_column: str | None = None,
    text_columns: list[str] | None = None,
    role_overrides: dict[str, SemanticRole] | None = None,
) -> ConfirmedRoles:
    """Apply explicit owner choices to inferred roles."""
    assignments = dict(inference.assignments)
    overrides = role_overrides or {}
    for column, role in overrides.items():
        if column not in assignments:
            raise ValueError(f"Cannot override unknown column: {column}")
        assignments[column] = role

    if target is not None and target not in assignments:
        raise ValueError(f"Unknown target column: {target}")
    if datetime_column is not None and datetime_column not in assignments:
        raise ValueError(f"Unknown datetime column: {datetime_column}")

    selected_features = list(features) if features is not None else list(inference.feature_candidates)
    for column in selected_features:
        if column not in assignments:
            raise ValueError(f"Unknown feature column: {column}")
    if target is not None and target in selected_features:
        selected_features.remove(target)

    selected_text = list(text_columns) if text_columns is not None else list(inference.text_candidates)
    for column in selected_text:
        if column not in assignments:
            raise ValueError(f"Unknown text column: {column}")

    if target is not None:
        assignments[target] = "target"
    if datetime_column is not None:
        assignments[datetime_column] = "datetime"
    for column in selected_text:
        if column != target:
            assignments[column] = "text"
    for column in selected_features:
        if column not in {target, datetime_column, *selected_text}:
            assignments[column] = "feature"

    return ConfirmedRoles(
        target=target,
        features=tuple(selected_features),
        datetime_column=datetime_column,
        text_columns=tuple(selected_text),
        assignments=assignments,
    )
