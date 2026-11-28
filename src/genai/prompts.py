import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.core.artifacts import load_json


def load_artifact_context(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Load only JSON artifact files into an interpretation context."""
    return {str(path): load_json(path) for path in paths}


def build_interpretation_prompt(
    metrics: Mapping[str, Any],
    *,
    task_name: str,
) -> str:
    """Build a prompt that contains only supplied task metrics."""
    context = json.dumps({"task": task_name, "metrics": metrics}, indent=2, sort_keys=True, default=str)
    return (
        "Interpret only the CONTEXT below for the named task.\n"
        "Use only values present in CONTEXT. If a metric is absent, say it is not available.\n"
        "Do not invent results, add external knowledge, or calculate unsupported numbers.\n"
        f"TASK: {task_name}\n"
        f"CONTEXT:\n{context}"
    )
