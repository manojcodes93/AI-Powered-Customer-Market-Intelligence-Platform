import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.genai.prompts import build_interpretation_prompt, load_artifact_context

Provider = Callable[[str], str]
_NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")


class GroundingError(ValueError):
    """Raised when a provider response contains unsupported numeric claims."""


@dataclass
class InterpretationResult:
    """Prompt, final interpretation, and provider usage record."""

    prompt: str
    interpretation: str
    provider_used: bool


def deterministic_summary(
    metrics: Mapping[str, Any],
    *,
    task_name: str,
) -> str:
    """Summarize only values present in the supplied metrics."""
    lines = [f"Artifact-only summary for {task_name}. No external provider was configured."]
    for key, value in metrics.items():
        if isinstance(value, Mapping):
            details = ", ".join(f"{nested_key}: {nested_value}" for nested_key, nested_value in value.items())
        elif isinstance(value, Sequence) and not isinstance(value, str):
            details = ", ".join(str(item) for item in value)
        else:
            details = str(value)
        lines.append(f"- {key}: {details}")
    return "\n".join(lines)


def validate_grounded_response(response: str, metrics: Mapping[str, Any]) -> None:
    """Reject provider responses containing numbers absent from the artifact context."""
    context = json.dumps(metrics, sort_keys=True, default=str)
    allowed = set(_NUMBER_PATTERN.findall(context))
    used = set(_NUMBER_PATTERN.findall(response))
    unsupported = used - allowed
    if unsupported:
        raise GroundingError(
            "Provider response contains unsupported numbers: " + ", ".join(sorted(unsupported))
        )


def interpret_metrics(
    metrics: Mapping[str, Any],
    *,
    task_name: str,
    provider: Provider | None = None,
) -> InterpretationResult:
    """Interpret metrics with an optional provider or a deterministic fallback."""
    prompt = build_interpretation_prompt(metrics, task_name=task_name)
    if provider is None:
        return InterpretationResult(
            prompt=prompt,
            interpretation=deterministic_summary(metrics, task_name=task_name),
            provider_used=False,
        )

    response = provider(prompt)
    if not isinstance(response, str):
        raise TypeError("Provider must return a string.")
    response = response.strip()
    validate_grounded_response(response, metrics)
    return InterpretationResult(
        prompt=prompt,
        interpretation=response,
        provider_used=True,
    )


def interpret_artifacts(
    paths: Sequence[str | Path],
    *,
    task_name: str,
    provider: Provider | None = None,
) -> InterpretationResult:
    """Build an interpretation from artifact JSON files only."""
    context = load_artifact_context(paths)
    return interpret_metrics(context, task_name=task_name, provider=provider)
