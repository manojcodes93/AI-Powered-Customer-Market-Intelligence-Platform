from __future__ import annotations

from typing import Any

from src.applications.catalogue import get_application
from src.applications.contracts import CompatibilityResult, ExecutionResult


def compatibility_options(results: list[CompatibilityResult]) -> dict[str, str]:
    """Return deterministic selectbox labels mapped to application ids."""
    options: dict[str, str] = {}
    for result in results:
        spec = get_application(result.application_id)
        label = (
            f"{spec.name} — {result.status.value} ({result.score:.0%}) | "
            f"{spec.implementation_status}"
        )
        options[label] = result.application_id
    return options


def compatibility_sections(result: CompatibilityResult) -> dict[str, list[str]]:
    """Return concise suitability sections for dashboard rendering."""
    spec = get_application(result.application_id)
    return {
        "overview": [
            f"Status: {result.status.value}",
            f"Feasibility score: {result.score:.2f} (not an accuracy estimate)",
            spec.purpose,
        ],
        "reasons": list(result.reasons),
        "needs_confirmation": list(result.needs_confirmation),
        "missing": list(result.missing),
        "warnings": list(result.warnings),
        "contract": [
            f"Algorithm: {spec.algorithm}",
            f"Baseline: {spec.baseline_strategy}",
            f"Input roles: {', '.join(spec.input_roles)}",
            f"Outputs: {', '.join(spec.output_artifacts)}",
            f"Implementation: {spec.implementation_status}",
        ],
        "limitations": list(spec.limitations),
    }


def interpretation_lines(result: ExecutionResult) -> list[str]:
    """Return human-readable lines from a deterministic execution interpretation."""
    interpretation = result.interpretation or {}
    lines = [str(interpretation.get("headline", result.status.value))]
    lines.extend(str(point) for point in interpretation.get("points", []))
    for metric in interpretation.get("metrics", []):
        if isinstance(metric, dict) and "name" in metric and "value" in metric:
            lines.append(f"{metric['name']}: {metric['value']}")
    lines.extend(str(item) for item in interpretation.get("warnings", []))
    return lines


def result_artifact_names(result: ExecutionResult) -> list[str]:
    """Return stable artifact keys for display or export."""
    return sorted(str(key) for key in result.artifacts)
