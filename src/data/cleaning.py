from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from .quality import QualityReport, assess_quality, compare_quality
from .schema import SchemaResult, normalize_columns

CleaningActionName = Literal[
    "normalize_column_names",
    "trim_strings",
    "blank_strings_to_null",
    "parse_datetime",
    "coerce_numeric",
    "drop_empty_rows",
    "drop_all_null_columns",
    "drop_duplicate_rows",
    "drop_columns",
    "impute_missing",
    "remove_outliers",
]


@dataclass(frozen=True)
class CleaningAction:
    """A predefined, inspectable cleaning operation."""

    action: CleaningActionName
    columns: tuple[str, ...]
    safe: bool
    reason: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "columns": list(self.columns),
            "safe": self.safe,
            "reason": self.reason,
            "parameters": self.parameters,
        }


@dataclass
class CleaningResult:
    """Outcome of applying a cleaning plan."""

    frame: pd.DataFrame
    applied: list[CleaningAction]
    skipped: list[CleaningAction]
    changes: dict[str, Any]
    quality_comparison: dict[str, Any]


def _string_columns(frame: pd.DataFrame) -> list[pd.Series]:
    return [frame[column] for column in frame.select_dtypes(include=["object", "string"]).columns]


def _has_trimmable_strings(frame: pd.DataFrame) -> bool:
    for series in _string_columns(frame):
        for value in series.to_numpy():
            if pd.isna(value):
                continue
            if isinstance(value, str) and value != value.strip():
                return True
    return False


def _has_blank_strings(frame: pd.DataFrame) -> bool:
    for series in _string_columns(frame):
        for value in series.to_numpy():
            if pd.isna(value):
                continue
            if isinstance(value, str) and value.strip() == "":
                return True
    return False


def _parse_ratio(series: pd.Series, parser: Any) -> float:
    sample = series.dropna().astype(str).head(500)
    if sample.empty:
        return 0.0
    return float(parser(sample).notna().mean())


def build_cleaning_plan(
    frame: pd.DataFrame,
    schema: SchemaResult | None = None,
    quality: QualityReport | None = None,
) -> list[CleaningAction]:
    """Build a deterministic plan with safe and approval-gated actions."""
    plan: list[CleaningAction] = []
    _, mapping = normalize_columns(frame)
    if any(original != normalized for original, normalized in mapping.items()):
        plan.append(
            CleaningAction(
                action="normalize_column_names",
                columns=tuple(map(mapping.get, frame.columns)),
                safe=True,
                reason="normalize column names while preserving originals in metadata",
            )
        )

    if _has_trimmable_strings(frame):
        plan.append(
            CleaningAction(
                action="trim_strings",
                columns=tuple(str(column) for column in frame.columns),
                safe=True,
                reason="leading and trailing whitespace was detected",
            )
        )
    if _has_blank_strings(frame):
        plan.append(
            CleaningAction(
                action="blank_strings_to_null",
                columns=tuple(str(column) for column in frame.columns),
                safe=True,
                reason="blank strings should be represented as missing values",
            )
        )

    type_map = {column.name: column.logical_type for column in schema.columns} if schema else {}
    for column in frame.columns:
        name = str(column)
        logical_type = type_map.get(name)
        if logical_type == "datetime" and not pd.api.types.is_datetime64_any_dtype(frame[column]):
            ratio = _parse_ratio(frame[column], lambda values: pd.to_datetime(values, errors="coerce", format="mixed"))
            if ratio >= 0.95:
                plan.append(
                    CleaningAction(
                        action="parse_datetime",
                        columns=(name,),
                        safe=True,
                        reason=f"{ratio:.1%} of values parse unambiguously as datetimes",
                    )
                )
        elif logical_type == "numeric" and not pd.api.types.is_numeric_dtype(frame[column]):
            ratio = _parse_ratio(frame[column], lambda values: pd.to_numeric(values, errors="coerce"))
            if ratio >= 0.95:
                plan.append(
                    CleaningAction(
                        action="coerce_numeric",
                        columns=(name,),
                        safe=True,
                        reason=f"{ratio:.1%} of values parse unambiguously as numbers",
                    )
                )

    if int(frame.isna().all(axis=1).sum()):
        plan.append(
            CleaningAction(
                action="drop_empty_rows",
                columns=(),
                safe=True,
                reason="entirely empty rows can be removed without information loss",
            )
        )
    all_null_columns = [str(column) for column in frame.columns if frame[column].isna().all()]
    if all_null_columns:
        plan.append(
            CleaningAction(
                action="drop_all_null_columns",
                columns=tuple(all_null_columns),
                safe=True,
                reason="entirely empty columns can be removed without information loss",
            )
        )

    if int(frame.duplicated().sum()):
        plan.append(
            CleaningAction(
                action="drop_duplicate_rows",
                columns=(),
                safe=False,
                reason="duplicate rows may represent valid repeated observations",
            )
        )
    missing_columns = [str(column) for column in frame.columns if frame[column].isna().any()]
    if missing_columns:
        plan.append(
            CleaningAction(
                action="impute_missing",
                columns=tuple(missing_columns),
                safe=False,
                reason="imputation changes observed values and requires approval",
                parameters={"strategy": "median_for_numeric_mode_for_other"},
            )
        )
    high_missing = [
        str(column)
        for column in frame.columns
        if len(frame) and frame[column].isna().mean() >= 0.5
    ]
    if high_missing:
        plan.append(
            CleaningAction(
                action="drop_columns",
                columns=tuple(high_missing),
                safe=False,
                reason="columns with at least 50% missing values require explicit removal approval",
            )
        )
    if quality:
        outlier_columns = [
            column.name for column in quality.columns if column.logical_type == "numeric" and column.outlier_count
        ]
        if outlier_columns:
            plan.append(
                CleaningAction(
                    action="remove_outliers",
                    columns=tuple(outlier_columns),
                    safe=False,
                    reason="IQR outlier removal can discard valid rare observations",
                    parameters={"method": "iqr_1_5"},
                )
            )
    return plan


def _remap_columns(columns: tuple[str, ...], mapping: dict[str, str]) -> tuple[str, ...]:
    return tuple(mapping.get(column, column) for column in columns)


def _apply_action(frame: pd.DataFrame, action: CleaningAction, changes: dict[str, Any]) -> pd.DataFrame:
    cleaned = frame.copy()
    columns = [column for column in action.columns if column in cleaned.columns]

    if action.action == "normalize_column_names":
        normalized, mapping = normalize_columns(cleaned)
        changes["renamed_columns"] = mapping
        return normalized

    if action.action == "trim_strings":
        count = 0
        for column in columns:
            series = cleaned[column]
            if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
                continue
            updated = series.map(lambda value: value.strip() if isinstance(value, str) else value)
            count += int((updated != series).sum())
            cleaned[column] = updated
        changes["trimmed_cells"] = count
        return cleaned

    if action.action == "blank_strings_to_null":
        count = 0
        for column in columns:
            series = cleaned[column]
            if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
                continue
            mask = series.map(lambda value: isinstance(value, str) and value.strip() == "")
            count += int(mask.sum())
            cleaned[column] = series.mask(mask, pd.NA)
        changes["blank_to_null_cells"] = count
        return cleaned

    if action.action == "parse_datetime":
        for column in columns:
            cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce", format="mixed")
        changes.setdefault("parsed_date_columns", []).extend(columns)
        return cleaned

    if action.action == "coerce_numeric":
        for column in columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        changes.setdefault("coerced_numeric_columns", []).extend(columns)
        return cleaned

    if action.action == "drop_empty_rows":
        mask = cleaned.isna().all(axis=1)
        changes["dropped_empty_rows"] = int(mask.sum())
        return cleaned.loc[~mask].reset_index(drop=True)

    if action.action == "drop_all_null_columns":
        all_null = [column for column in columns if cleaned[column].isna().all()]
        changes["dropped_all_null_columns"] = all_null
        return cleaned.drop(columns=all_null)

    if action.action == "drop_duplicate_rows":
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        changes["dropped_duplicate_rows"] = before - len(cleaned)
        return cleaned

    if action.action == "drop_columns":
        cleaned = cleaned.drop(columns=columns, errors="ignore")
        changes["dropped_columns"] = columns
        return cleaned

    if action.action == "impute_missing":
        for column in columns:
            series = cleaned[column]
            if pd.api.types.is_numeric_dtype(series):
                value = series.median()
            else:
                modes = series.mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else "Unknown"
            cleaned[column] = series.fillna(value)
        changes["imputed_columns"] = columns
        return cleaned

    if action.action == "remove_outliers":
        mask = pd.Series(False, index=cleaned.index)
        for column in columns:
            numeric = pd.to_numeric(cleaned[column], errors="coerce")
            q1 = numeric.quantile(0.25)
            q3 = numeric.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            mask |= (numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)
        changes["removed_outlier_rows"] = int(mask.sum())
        return cleaned.loc[~mask].reset_index(drop=True)

    raise ValueError(f"Unsupported cleaning action: {action.action}")


def apply_cleaning_plan(
    frame: pd.DataFrame,
    plan: list[CleaningAction],
    *,
    approved_actions: set[str] | None = None,
) -> CleaningResult:
    """Apply safe actions and only the destructive actions explicitly approved."""
    approved = approved_actions or set()
    before_quality = assess_quality(frame)
    cleaned = frame.copy()
    applied: list[CleaningAction] = []
    skipped: list[CleaningAction] = []
    changes: dict[str, Any] = {}
    mapping: dict[str, str] = {}

    for action in plan:
        if not action.safe and action.action not in approved:
            skipped.append(action)
            continue
        remapped = CleaningAction(
            action=action.action,
            columns=_remap_columns(action.columns, mapping),
            safe=action.safe,
            reason=action.reason,
            parameters=dict(action.parameters),
        )
        cleaned = _apply_action(cleaned, remapped, changes)
        if action.action == "normalize_column_names":
            mapping = dict(changes.get("renamed_columns", {}))
        applied.append(action)

    after_quality = assess_quality(cleaned)
    return CleaningResult(
        frame=cleaned,
        applied=applied,
        skipped=skipped,
        changes=changes,
        quality_comparison=compare_quality(before_quality, after_quality),
    )


def apply_safe_cleaning(
    frame: pd.DataFrame,
    plan: list[CleaningAction],
) -> CleaningResult:
    """Apply only safe, predefined cleaning actions."""
    return apply_cleaning_plan(frame, plan, approved_actions=set())
