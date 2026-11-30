import pytest

from src.genai.schemas import (
    ExplanationResponse,
    IntentName,
    IntentResponse,
    RecommendationItem,
    RecommendationResponse,
)
from src.genai.validation import parse_model_json, validate_grounding

CONTEXT = {
    "schema": {
        "columns": [
            {"name": "amount", "original_name": "Amount"},
        ]
    },
    "confirmed_roles": {"target": "label", "features": ["amount"]},
    "eda": {"metrics": {"quality_score": 88.5}},
    "artifacts": {"data_quality": {"metrics": {"rows": 100}}},
}


def test_parse_model_json_rejects_invalid_json():
    with pytest.raises(ValueError):
        parse_model_json("{not json", IntentResponse)


def test_parse_model_json_rejects_schema_violation():
    with pytest.raises(ValueError):
        parse_model_json(
            '{"intent":"general","confidence":2,"rationale":"Too confident."}',
            IntentResponse,
        )


def test_parse_model_json_accepts_valid_response():
    response = parse_model_json(
        '{"intent":"general","confidence":0.7,"rationale":"Understood."}',
        IntentResponse,
    )

    assert response.intent == IntentName.GENERAL
    assert response.confidence == 0.7


def test_validate_grounding_flags_invented_column_and_metric():
    response = ExplanationResponse(
        finding_id=None,
        explanation="FAKE_COLUMN_999 reports 999999.",
        caution="Only computed artifacts were used.",
    )

    result = validate_grounding(response, CONTEXT)

    assert result.is_grounded is False
    assert any("FAKE_COLUMN_999" in issue for issue in result.issues)
    assert any("999999" in issue for issue in result.issues)


def test_validate_grounding_accepts_grounded_response():
    response = ExplanationResponse(
        finding_id=None,
        explanation="Column amount has quality_score 88.5.",
        caution="Only computed artifacts were used.",
    )

    result = validate_grounding(response, CONTEXT)

    assert result.is_grounded is True
    assert result.issues == []


def test_validate_grounding_tolerates_equivalent_numeric_formatting():
    response = ExplanationResponse(
        finding_id=None,
        explanation="Column amount has quality_score 88.5000.",
        caution="Only computed artifacts were used.",
    )

    result = validate_grounding(response, CONTEXT)

    assert result.is_grounded is True


def test_validate_grounding_rejects_unknown_recommendation_id():
    context = {
        **CONTEXT,
        "compatibility_results": [
            {"application_id": "classification", "status": "ready", "score": 0.9}
        ],
    }
    response = RecommendationResponse(
        recommendations=[
            RecommendationItem(
                application_id="missing_app", reason="Computed basis.", confidence=0.9
            )
        ]
    )

    result = validate_grounding(response, context)

    assert result.is_grounded is False
    assert any("unknown application" in issue for issue in result.issues)


def test_validate_grounding_rejects_llm_invented_confidence_and_ineligible_app():
    context = {
        **CONTEXT,
        "compatibility_results": [
            {"application_id": "classification", "status": "ready", "score": 0.8},
            {"application_id": "forecasting", "status": "unsupported", "score": 0.1},
        ],
    }
    response = RecommendationResponse(
        recommendations=[
            RecommendationItem(
                application_id="classification", reason="Computed basis.", confidence=0.99
            ),
            RecommendationItem(
                application_id="forecasting", reason="Computed basis.", confidence=0.95
            ),
        ]
    )

    result = validate_grounding(response, context)

    assert result.is_grounded is False
    assert any("does not match" in issue for issue in result.issues)
    assert any("ineligible application" in issue for issue in result.issues)
