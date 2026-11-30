from __future__ import annotations

import pandas as pd

from src.data.quality import QualityReport
from src.data.roles import ConfirmedRoles, RoleInference, infer_roles
from src.data.schema import SchemaResult

from .catalogue import list_applications
from .contracts import ApplicationCategory, ApplicationSpec, ApplicationStatus, CompatibilityResult


def _series(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    for column in frame.columns:
        if str(column) == name:
            return frame[column]
    raise KeyError(name)


def _column_names(frame: pd.DataFrame) -> list[str]:
    return [str(column) for column in frame.columns]


def _existing(names: list[str] | tuple[str, ...], columns: list[str]) -> list[str]:
    return [str(name) for name in names if str(name) in columns]


def _logical_type_map(schema: SchemaResult | None) -> dict[str, str]:
    if schema is None:
        return {}
    mapping: dict[str, str] = {}
    for column in schema.columns:
        logical_type = str(column.logical_type)
        mapping[str(column.name)] = logical_type
        mapping[str(column.original_name)] = logical_type
    for original, normalized in schema.column_mapping.items():
        logical_type = mapping.get(str(original))
        if logical_type is not None:
            mapping[str(normalized)] = logical_type
    return mapping


def _is_numeric_like(series: pd.Series, logical_type: str | None = None) -> bool:
    if logical_type == "numeric":
        return True
    if logical_type is not None and logical_type in {
        "datetime",
        "text",
        "boolean",
        "categorical",
    }:
        return False
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return True
    sample = series.dropna().astype(str).head(200)
    sample = sample[sample.str.strip().ne("")]
    if sample.empty:
        return False
    converted = pd.to_numeric(sample, errors="coerce")
    return float(converted.notna().mean()) >= 0.9


def _is_string_like(series: pd.Series, logical_type: str | None = None) -> bool:
    if logical_type in {"numeric", "datetime", "boolean"}:
        return False
    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_categorical_dtype(series)
    ):
        return False
    sample = series.dropna().astype(str).str.strip()
    sample = sample[sample.ne("")]
    if sample.empty:
        return False
    average_length = float(sample.str.len().mean())
    average_words = float(sample.str.split().str.len().mean())
    return logical_type == "text" or average_length >= 10 or average_words >= 3


def _parse_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError):
        return pd.to_datetime(series, errors="coerce")


def _is_parseable_datetime(series: pd.Series, logical_type: str | None = None) -> bool:
    if logical_type in {"numeric", "text", "boolean"} or _is_numeric_like(
        series, logical_type
    ):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    parsed = _parse_datetime(non_null)
    return float(parsed.notna().mean()) >= 0.8


def _numeric_columns(
    frame: pd.DataFrame,
    columns: list[str],
    type_map: dict[str, str],
) -> list[str]:
    return [
        name
        for name in columns
        if _is_numeric_like(_series(frame, name), type_map.get(name))
    ]


def _text_candidates(
    frame: pd.DataFrame,
    columns: list[str],
    type_map: dict[str, str],
    roles: ConfirmedRoles | None,
    schema: SchemaResult | None,
    inference: RoleInference,
) -> list[str]:
    if roles is not None and roles.text_columns:
        return [
            name
            for name in _existing(roles.text_columns, columns)
            if _is_string_like(_series(frame, name), type_map.get(name))
        ]
    source = (
        schema.roles.text_candidates if schema is not None else inference.text_candidates
    )
    return [
        name
        for name in _existing(source, columns)
        if _is_string_like(_series(frame, name), type_map.get(name))
    ]


def _datetime_candidates(
    frame: pd.DataFrame,
    columns: list[str],
    type_map: dict[str, str],
    roles: ConfirmedRoles | None,
    schema: SchemaResult | None,
    inference: RoleInference,
) -> list[str]:
    if roles is not None and roles.datetime_column is not None:
        name = str(roles.datetime_column)
        if name in columns and _is_parseable_datetime(
            _series(frame, name), type_map.get(name)
        ):
            return [name]
        return []
    source = (
        schema.roles.datetime_candidates
        if schema is not None
        else inference.datetime_candidates
    )
    return [
        name
        for name in _existing(source, columns)
        if _is_parseable_datetime(_series(frame, name), type_map.get(name))
    ]


def _target_candidates(
    frame: pd.DataFrame,
    columns: list[str],
    roles: ConfirmedRoles | None,
    schema: SchemaResult | None,
    inference: RoleInference,
) -> list[str]:
    if roles is not None and roles.target is not None:
        return _existing([str(roles.target)], columns)
    source = (
        schema.roles.target_candidates if schema is not None else inference.target_candidates
    )
    return _existing(source, columns)


def _feature_candidates(
    frame: pd.DataFrame,
    columns: list[str],
    roles: ConfirmedRoles | None,
    schema: SchemaResult | None,
    inference: RoleInference,
) -> list[str]:
    if roles is not None and roles.features:
        features = _existing(roles.features, columns)
    else:
        source = (
            schema.roles.feature_candidates
            if schema is not None
            else inference.feature_candidates
        )
        features = _existing(source, columns)
    if roles is not None and roles.target is not None:
        target = str(roles.target)
        features = [name for name in features if name != target]
    return features


def _is_binary_target(series: pd.Series) -> bool:
    return int(series.dropna().nunique()) == 2


def _is_label_target(series: pd.Series, logical_type: str | None = None) -> bool:
    distinct = int(series.dropna().nunique())
    if distinct < 2 or distinct > 30:
        return False
    return logical_type not in {"datetime", "text"}


def _completeness(frame: pd.DataFrame, quality: QualityReport | None) -> float:
    if quality is not None:
        return max(0.0, min(1.0, 1.0 - float(quality.missing_pct)))
    total_cells = len(frame) * len(frame.columns)
    if total_cells == 0:
        return 1.0
    missing_cells = int(frame.isna().sum().sum())
    return max(0.0, min(1.0, 1.0 - missing_cells / total_cells))


def _quality_component(frame: pd.DataFrame, quality: QualityReport | None) -> float:
    if quality is not None:
        return max(0.0, min(1.0, float(quality.quality_score) / 100.0))
    return _completeness(frame, None)


def _base_score(
    frame: pd.DataFrame,
    spec: ApplicationSpec,
    quality: QualityReport | None,
) -> float:
    row_factor = min(len(frame) / max(spec.min_rows, 1), 3.0) / 3.0
    completeness = _completeness(frame, quality)
    quality_component = _quality_component(frame, quality)
    score = 0.55 + 0.20 * row_factor + 0.15 * completeness + 0.10 * quality_component
    return round(max(0.0, min(1.0, score)), 4)


def score_compatibility(
    frame: pd.DataFrame,
    spec: ApplicationSpec,
    *,
    schema: SchemaResult | None = None,
    quality: QualityReport | None = None,
    roles: ConfirmedRoles | None = None,
) -> CompatibilityResult:
    """Score one application with deterministic Python rules only."""
    columns = _column_names(frame)
    type_map = _logical_type_map(schema)
    inference = infer_roles(frame)

    reasons: list[str] = []
    missing: list[str] = []
    needs_confirmation: list[str] = []

    numeric = _numeric_columns(frame, columns, type_map)
    text = _text_candidates(frame, columns, type_map, roles, schema, inference)
    datetimes = _datetime_candidates(frame, columns, type_map, roles, schema, inference)
    targets = _target_candidates(frame, columns, roles, schema, inference)
    features: list[str] = []

    if spec.requires_target or spec.requires_confirmed_features:
        features = _feature_candidates(frame, columns, roles, schema, inference)

    rows = len(frame)
    if rows < spec.min_rows:
        missing.append(f"at least {spec.min_rows} rows (found {rows})")
    else:
        reasons.append(f"{rows} rows meet the {spec.min_rows}-row minimum")

    if spec.min_numeric_features > 0:
        if len(numeric) < spec.min_numeric_features:
            missing.append(
                f"at least {spec.min_numeric_features} numeric columns "
                f"(found {len(numeric)})"
            )
        else:
            reasons.append(
                f"{len(numeric)} numeric columns meet the "
                f"{spec.min_numeric_features}-column minimum"
            )

    if spec.min_text_columns > 0:
        if len(text) < spec.min_text_columns:
            missing.append(
                f"at least {spec.min_text_columns} string-like text column(s) "
                f"(found {len(text)})"
            )
        else:
            reasons.append(
                f"{len(text)} string-like text column(s) are available"
            )

    if spec.requires_target:
        if not targets:
            missing.append("a target column")
        else:
            reasons.append("a target column is available")
            confirmed_target = str(roles.target) if roles is not None and roles.target is not None else None
            target_name = confirmed_target if confirmed_target in targets else None
            if target_name is not None:
                target_series = _series(frame, target_name)
                target_type = type_map.get(target_name)
                numeric_target = _is_numeric_like(target_series, target_type)
                label_target = _is_label_target(target_series, target_type)
                if spec.category in {
                    ApplicationCategory.REGRESSION,
                    ApplicationCategory.FORECASTING,
                }:
                    if not numeric_target or int(target_series.dropna().nunique()) < 3:
                        missing.append(
                            "a continuous numeric target with at least three distinct values"
                        )
                    else:
                        reasons.append("a continuous numeric target is available")
                elif spec.category in {
                    ApplicationCategory.CLASSIFICATION,
                    ApplicationCategory.CHURN,
                    ApplicationCategory.TEXT,
                }:
                    if not label_target:
                        missing.append("a categorical label target with 2 to 30 distinct values")
                    else:
                        reasons.append("a categorical label target is available")
        if spec.requires_binary_target:
            binary_targets = [
                name for name in targets if _is_binary_target(_series(frame, name))
            ]
            if not binary_targets:
                missing.append(
                    "a binary target with exactly two non-null unique values"
                )
            else:
                reasons.append("a binary target with two non-null classes is available")

    if spec.requires_datetime:
        if not datetimes:
            missing.append("a parseable datetime column")
        else:
            reasons.append("a parseable datetime column is available")

    if spec.requires_target or spec.requires_confirmed_features:
        if not features:
            missing.append("at least one feature column")
        else:
            reasons.append(f"{len(features)} candidate feature column(s) are available")

    if spec.requires_target:
        if roles is None or roles.target is None:
            needs_confirmation.append("target column")
            if len(targets) > 1:
                needs_confirmation.append(
                    f"unambiguous target column; {len(targets)} candidates were inferred"
                )
        if roles is None or not roles.features:
            needs_confirmation.append("feature columns")
    elif spec.requires_confirmed_features:
        if roles is None or not roles.features:
            needs_confirmation.append("feature columns")

    if spec.requires_datetime:
        if roles is None or roles.datetime_column is None:
            needs_confirmation.append("datetime column")

    if spec.min_text_columns > 0:
        if roles is None or not roles.text_columns:
            needs_confirmation.append("text columns")

    base_score = _base_score(frame, spec, quality)

    if missing:
        status = ApplicationStatus.UNSUPPORTED
        score = round(min(0.2, base_score * 0.2), 4)
        reasons.insert(0, "At least one hard eligibility gate failed.")
    elif needs_confirmation:
        status = ApplicationStatus.NEEDS_INFORMATION
        score = 0.6
        reasons.insert(
            0, "Data shape is compatible, but owner confirmation is required."
        )
    else:
        score = base_score
        if score >= 0.75:
            status = ApplicationStatus.READY
            reasons.insert(0, "All hard eligibility gates passed.")
        else:
            status = ApplicationStatus.LIMITED
            score = max(0.4, score)
            reasons.insert(0, "Hard gates passed but data coverage is limited.")

    return CompatibilityResult(
        application_id=spec.id,
        status=status,
        score=score,
        reasons=reasons,
        missing=missing,
        needs_confirmation=needs_confirmation,
    )


def rank_applications(
    frame: pd.DataFrame,
    *,
    schema: SchemaResult | None = None,
    quality: QualityReport | None = None,
    roles: ConfirmedRoles | None = None,
) -> list[CompatibilityResult]:
    """Rank all catalogue applications by deterministic compatibility score."""
    results = [
        score_compatibility(frame, spec, schema=schema, quality=quality, roles=roles)
        for spec in list_applications()
    ]
    return sorted(results, key=lambda result: (-result.score, result.application_id))
