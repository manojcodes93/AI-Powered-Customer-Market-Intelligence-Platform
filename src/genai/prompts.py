"""Prompt construction and context sanitization for grounded assistance."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.core.artifacts import load_json

_BLOCKED_CONTEXT_KEYS = {
    "data",
    "raw_rows",
    "records",
    "row_examples",
    "rows_sample",
    "sample_rows",
}
_DROP = object()


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:2000]
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if name.strip().lower() in _BLOCKED_CONTEXT_KEYS:
                continue
            sanitized_item = _sanitize_value(item)
            if sanitized_item is not _DROP:
                cleaned[name[:2000]] = sanitized_item
        return cleaned
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        items = list(value[:25])
        return [
            item
            for item in (_sanitize_value(entry) for entry in items)
            if item is not _DROP
        ]
    return _DROP


def sanitize_context(context: dict[str, Any]) -> dict[str, Any]:
    """Remove raw-row keys and keep only JSON-safe context values."""
    cleaned = _sanitize_value(context)
    return cleaned if isinstance(cleaned, dict) else {}


def load_artifact_context(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Load only JSON artifact files into an interpretation context."""
    return {str(path): load_json(path) for path in paths}


def build_interpretation_prompt(
    metrics: Mapping[str, Any],
    *,
    task_name: str,
) -> str:
    """Build a prompt that contains only supplied task metrics."""
    context = json.dumps(
        {"task": task_name, "metrics": metrics},
        indent=2,
        sort_keys=True,
        default=str,
    )
    return (
        "Interpret only the CONTEXT below for the named task.\n"
        "Use only values present in CONTEXT. If a metric is absent, say it is not available.\n"
        "Do not invent results, add external knowledge, or calculate unsupported numbers.\n"
        f"TASK: {task_name}\n"
        f"CONTEXT:\n{context}"
    )


def build_system_prompt() -> str:
    """Return strict rules for non-agentic, artifact-grounded responses."""
    return (
        "You are a grounded MarketMind assistant.\n"
        "No agents. No tools. No function calling. No raw rows.\n"
        "Never invent metrics, columns, findings, or values.\n"
        "Use only the supplied computed artifacts and computed context.\n"
        "If information is missing, say it is not available.\n"
        "Return only the requested JSON schema."
    )


def build_user_prompt(question: str, context: dict[str, Any]) -> str:
    """Build a compact user prompt containing sanitized computed context."""
    compact_context = json.dumps(
        sanitize_context(context),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        allow_nan=False,
    )
    return f"QUESTION:\n{question}\nCONTEXT:\n{compact_context}"
