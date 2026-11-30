"""Parsing and grounding checks for Groq-generated structured responses."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel

from src.genai.schemas import IntentName

_COLUMN_TOKEN_PATTERN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_NUMBER_TOKEN_PATTERN = re.compile(
    r"(?<![\w./:-])\d+(?:\.\d+)?(?![\w/:-]|\.\d)"
)
_GENERIC_METRIC_KEYS = {
    "column_count",
    "columns",
    "count",
    "duplicate_row_pct",
    "duplicate_rows",
    "missing_cells",
    "missing_pct",
    "quality_score",
    "row_count",
    "rows",
}
_GENERIC_WORDS = {
    "application",
    "applications",
    "artifact",
    "artifacts",
    "available",
    "caution",
    "column",
    "columns",
    "computed",
    "confidence",
    "count",
    "data",
    "dataset",
    "evidence",
    "explanation",
    "finding",
    "findings",
    "general",
    "intent",
    "json",
    "limited",
    "metric",
    "metrics",
    "mode",
    "none",
    "not",
    "only",
    "profile",
    "quality",
    "ready",
    "reason",
    "recommendation",
    "recommendations",
    "rationale",
    "rows",
    "schema",
    "score",
    "source",
    "sources",
    "statement",
    "status",
    "support",
    "unsupported",
    "value",
    "values",
    "warning",
    "warnings",
} | {item.value for item in IntentName}


@dataclass
class GroundingResult:
    is_grounded: bool
    issues: list[str]


def parse_model_json(raw: str, schema: type[BaseModel]) -> BaseModel:
    """Parse JSON text and validate it against a Pydantic schema."""
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Response was not valid JSON.") from exc
    try:
        return schema.model_validate(payload)
    except Exception as exc:
        raise ValueError("Response did not match the requested schema.") from exc


def _string_values(value: Any) -> Iterator[str]:
    if isinstance(value, BaseModel):
        yield from _string_values(value.model_dump())
    elif isinstance(value, Enum):
        yield str(value.value)
    elif isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _string_values(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _string_values(item)


def _named_values(value: Any, keys: tuple[str, ...]) -> Iterator[str]:
    if isinstance(value, Mapping):
        for key in keys:
            item = value.get(key)
            if item is not None:
                yield str(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _named_values(item, keys)


def _collect_allowed_columns(context: Mapping[str, Any]) -> set[str]:
    allowed: set[str] = set()
    schema = context.get("schema")
    if isinstance(schema, Mapping):
        columns = schema.get("columns", [])
        if isinstance(columns, Mapping):
            for name, item in columns.items():
                allowed.add(str(name))
                allowed.update(_named_values(item, ("name", "original_name")))
        else:
            allowed.update(_named_values(columns, ("name", "original_name")))

    confirmed = context.get("confirmed_roles")
    if confirmed is None and isinstance(schema, Mapping):
        confirmed = schema.get("confirmed_roles")
    if isinstance(confirmed, Mapping):
        for key in ("target", "datetime_column", "text", "text_column"):
            item = confirmed.get(key)
            if item is not None:
                allowed.add(str(item))
        for key in ("features", "text_columns", "columns"):
            allowed.update(_named_values(confirmed.get(key), ("",)))
            items = confirmed.get(key)
            if isinstance(items, (list, tuple, set, frozenset)):
                allowed.update(str(item) for item in items)
    return allowed


def _collect_allowed_identifiers(context: Mapping[str, Any]) -> set[str]:
    allowed: set[str] = set()
    candidates: list[Any] = []
    for key in ("finding", "findings"):
        value = context.get(key)
        if value is not None:
            candidates.append(value)
    eda = context.get("eda")
    if isinstance(eda, Mapping) and "findings" in eda:
        candidates.append(eda["findings"])

    for item in candidates:
        if isinstance(item, Mapping):
            if item.get("id") is not None:
                allowed.add(str(item["id"]))
        elif isinstance(item, (list, tuple)):
            for entry in item:
                if isinstance(entry, Mapping) and entry.get("id") is not None:
                    allowed.add(str(entry["id"]))
    return allowed


def _collect_allowed_metric_keys(context: Mapping[str, Any]) -> set[str]:
    allowed = set(_GENERIC_METRIC_KEYS)
    eda = context.get("eda")
    if isinstance(eda, Mapping) and isinstance(eda.get("metrics"), Mapping):
        allowed.update(str(key) for key in eda["metrics"].keys())

    artifacts = context.get("artifacts")
    candidates: list[Any] = []
    if isinstance(artifacts, Mapping):
        candidates.extend(artifacts.values())
        if "metrics" in artifacts:
            candidates.append(artifacts)
    elif isinstance(artifacts, (list, tuple)):
        candidates.extend(artifacts)
    for item in candidates:
        if isinstance(item, Mapping) and isinstance(item.get("metrics"), Mapping):
            allowed.update(str(key) for key in item["metrics"].keys())
    return allowed


def _allowed_numbers(context: Mapping[str, Any]) -> tuple[set[str], set[float]]:
    serialized = json.dumps(context, sort_keys=True, default=str)
    tokens = set(_NUMBER_TOKEN_PATTERN.findall(serialized))
    values: set[float] = set()
    for token in tokens:
        try:
            values.add(float(token))
        except ValueError:
            continue
    return tokens, values


def _is_column_like(token: str) -> bool:
    if "_" in token:
        return True
    if any(character.isdigit() for character in token) and any(
        character.isalpha() for character in token
    ):
        return True
    return len(token) > 2 and token.isupper()


def _number_is_allowed(
    token: str,
    allowed_tokens: set[str],
    allowed_values: set[float],
) -> bool:
    if token in allowed_tokens:
        return True
    try:
        value = float(token)
    except ValueError:
        return False
    return any(
        math.isclose(value, allowed, rel_tol=1e-9, abs_tol=1e-9)
        for allowed in allowed_values
    )


def validate_grounding(response: BaseModel, context: dict[str, Any]) -> GroundingResult:
    """Check that response text only references supplied columns and metrics."""
    issues: list[str] = []
    allowed_columns = _collect_allowed_columns(context)
    allowed_metric_keys = _collect_allowed_metric_keys(context)
    allowed_identifiers = _collect_allowed_identifiers(context)
    allowed_words = {
        value.lower()
        for value in (
            allowed_columns | allowed_metric_keys | allowed_identifiers | _GENERIC_WORDS
        )
    }
    number_tokens, number_values = _allowed_numbers(context)

    for text in _string_values(response):
        for token in _COLUMN_TOKEN_PATTERN.findall(text):
            if token.lower() in allowed_words:
                continue
            if not _is_column_like(token):
                continue
            issues.append(f"Response references unknown column-like token: {token}.")
        for token in _NUMBER_TOKEN_PATTERN.findall(text):
            if _number_is_allowed(token, number_tokens, number_values):
                continue
            issues.append(f"Response contains unsupported numeric value: {token}.")

    return GroundingResult(is_grounded=not issues, issues=sorted(set(issues)))
