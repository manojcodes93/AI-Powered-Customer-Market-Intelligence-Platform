import json

import pandas as pd
import pytest

from src.applications import list_applications
from src.applications.contracts import ApplicationApproval, ExecutionStatus
from src.applications.executor import execute_application
from src.applications.interpretation import build_application_interpretation
from src.data.roles import confirm_roles, infer_roles
from src.genai.schemas import ExplanationResponse, RecommendationItem, RecommendationResponse
from src.genai.validation import validate_grounding


def _approved() -> ApplicationApproval:
    return ApplicationApproval(
        application_approved=True,
        target_confirmed=True,
        features_confirmed=True,
        model_training_approved=True,
    )


def _assert_no_tabular(value):
    if isinstance(value, (pd.DataFrame, pd.Series)):
        raise AssertionError("Interpretation contains raw tabular data")
    if isinstance(value, dict):
        for item in value.values():
            _assert_no_tabular(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_tabular(item)


def test_every_application_id_produces_complete_structured_interpretation():
    required_keys = {
        "headline",
        "points",
        "metrics",
        "limitations",
        "algorithm",
        "baseline_strategy",
    }

    for spec in list_applications():
        interpretation = build_application_interpretation(
            spec,
            ExecutionStatus.SUCCESS,
            metrics={"accuracy": 0.75, "custom_metric": 2},
            artifacts={"artifact_a": {}, "artifact_b": {}},
            messages=["Computed warning text."],
        )

        assert interpretation["application_id"] == spec.id
        assert required_keys <= set(interpretation)
        assert isinstance(interpretation["headline"], str) and interpretation["headline"]
        assert isinstance(interpretation["points"], list) and interpretation["points"]
        assert isinstance(interpretation["metrics"], list) and interpretation["metrics"]
        assert all({"name", "value"} <= set(row) for row in interpretation["metrics"])
        assert interpretation["limitations"] == list(spec.limitations)
        assert interpretation["algorithm"] == spec.algorithm
        assert interpretation["baseline_strategy"] == spec.baseline_strategy
        assert interpretation["warnings"] == ["Computed warning text."]
        assert interpretation["artifacts"] == ["artifact_a", "artifact_b"]
        assert interpretation["input_roles"] == list(spec.input_roles)


def test_execution_interpretation_excludes_raw_rows_and_sentinel_values():
    sentinel = "RAW_ROW_SENTINEL_918273"
    frame = pd.DataFrame(
        {
            "amount": [11, 22, 33, 44],
            "note": [sentinel, "second raw value", sentinel, "fourth raw value"],
            "label": ["a", "b", "a", "b"],
        }
    )

    result = execute_application("data_quality_report", frame, None, _approved())

    assert result.status is ExecutionStatus.SUCCESS
    serialized = json.dumps(result.interpretation, sort_keys=True)
    assert "RAW_ROW" not in serialized
    assert sentinel not in serialized
    assert "second raw value" not in serialized
    assert "fourth raw value" not in serialized
    _assert_no_tabular(result.interpretation)


@pytest.mark.parametrize(
    ("status", "headline_fragment"),
    [
        (ExecutionStatus.BLOCKED, "blocked before execution"),
        (ExecutionStatus.ERROR, "could not be completed"),
    ],
)
def test_blocked_and_error_interpretations_are_grounded_in_status(status, headline_fragment):
    for spec in list_applications():
        interpretation = build_application_interpretation(
            spec,
            status,
            metrics={},
            artifacts={},
            messages=["Supplied reason for the outcome."],
        )

        assert headline_fragment in interpretation["headline"]
        assert "completed with computed results" not in interpretation["headline"]
        assert interpretation["metrics"] == []
        assert interpretation["artifacts"] == []
        assert interpretation["warnings"] == ["Supplied reason for the outcome."]
        assert "Supplied reason for the outcome." in interpretation["points"]


def test_blocked_execution_interpretation_matches_execution_status():
    frame = pd.DataFrame({"amount": [1, 2, 3], "label": ["a", "b", "a"]})
    roles = confirm_roles(
        infer_roles(frame),
        target="label",
        features=["amount"],
        text_columns=[],
    )

    result = execute_application(
        "classification", frame, roles, ApplicationApproval()
    )

    assert result.status is ExecutionStatus.BLOCKED
    assert result.interpretation["headline"] == "Classification was blocked before execution."
    assert result.interpretation["metrics"] == []
    assert any(
        "does not allow execution" in point for point in result.interpretation["points"]
    )


def test_recommendation_with_unknown_application_id_is_not_grounded():
    context = {
        "compatibility_results": [
            {"application_id": "data_quality_report", "status": "ready", "score": 0.9}
        ]
    }
    response = RecommendationResponse(
        recommendations=[
            RecommendationItem(
                application_id="unknown_application",
                reason="Computed profile supports this application.",
                confidence=0.8,
            )
        ]
    )

    result = validate_grounding(response, context)

    assert result.is_grounded is False
    assert any("unknown application" in issue for issue in result.issues)


def test_explanation_with_unknown_finding_id_is_not_grounded():
    context = {
        "findings": [{"id": "finding_001", "statement": "Quality is stable."}],
        "schema": {"columns": [{"name": "amount"}]},
    }
    response = ExplanationResponse(
        finding_id="missing_finding",
        explanation="Computed profile supports this statement.",
        caution="Grounded in supplied artifacts.",
    )

    result = validate_grounding(response, context)

    assert result.is_grounded is False
    assert any("unknown finding" in issue for issue in result.issues)
