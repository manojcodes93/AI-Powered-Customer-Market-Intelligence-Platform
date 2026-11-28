import pytest

from src.core.artifacts import save_json
from src.genai.interpreter import (
    GroundingError,
    interpret_artifacts,
    interpret_metrics,
    validate_grounded_response,
)
from src.genai.prompts import build_interpretation_prompt, load_artifact_context

METRICS = {"accuracy": 0.91, "rows": 100, "model": "LogisticRegression"}


def test_prompt_contains_only_supplied_metrics():
    prompt = build_interpretation_prompt(METRICS, task_name="churn")

    assert "TASK: churn" in prompt
    assert "0.91" in prompt
    assert "Do not invent results" in prompt


def test_deterministic_summary_uses_actual_values_only():
    result = interpret_metrics(METRICS, task_name="churn")

    assert result.provider_used is False
    assert "0.91" in result.interpretation
    assert "LogisticRegression" in result.interpretation


def test_provider_response_is_accepted_when_grounded():
    result = interpret_metrics(
        METRICS,
        task_name="churn",
        provider=lambda prompt: "Accuracy is 0.91 across 100 rows.",
    )

    assert result.provider_used is True
    assert result.interpretation.startswith("Accuracy is 0.91")


def test_provider_response_rejects_unsupported_numbers():
    with pytest.raises(GroundingError, match="0.99"):
        interpret_metrics(
            METRICS,
            task_name="churn",
            provider=lambda prompt: "Accuracy is 0.99.",
        )


def test_validate_grounded_response_allows_no_numbers():
    validate_grounded_response("The artifact reports available metrics only.", METRICS)


def test_interpret_artifacts_loads_json_only(tmp_path):
    path = save_json(METRICS, "metrics.json", subdirectory="churn", root=tmp_path)

    context = load_artifact_context([path])
    result = interpret_artifacts([path], task_name="churn")

    assert context[str(path)] == METRICS
    assert "0.91" in result.interpretation
