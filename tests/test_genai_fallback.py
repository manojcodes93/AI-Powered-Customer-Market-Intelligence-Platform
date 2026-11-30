from src.genai.fallback import (
    deterministic_explanation,
    deterministic_intent,
    deterministic_recommendations,
)
from src.genai.schemas import IntentName


def test_deterministic_intent_is_stable_and_keyword_based():
    question = "What is the data quality and missing values?"

    first = deterministic_intent(question)
    second = deterministic_intent(question)

    assert first == second
    assert first.intent == IntentName.QUALITY
    assert 0.6 <= first.confidence <= 0.9
    assert "quality" in first.rationale
    assert deterministic_intent("hello there").intent == IntentName.GENERAL
    assert deterministic_intent("hello there").confidence == 0.6


def test_deterministic_recommendations_sort_by_score_then_id_and_limit_to_five():
    results = [
        {"application_id": "c", "status": "LIMITED", "score": 0.7},
        {"application_id": "b", "status": "ready", "score": 0.9},
        {"application_id": "a", "status": "READY", "score": 0.9},
        {"application_id": "unsupported", "status": "unsupported", "score": 1.0},
        {"application_id": "d", "status": "limited", "score": 0.6},
        {"application_id": "e", "status": "ready", "score": 0.5},
        {"application_id": "f", "status": "ready", "score": 0.4},
    ]

    response = deterministic_recommendations(results)

    assert [item.application_id for item in response.recommendations] == [
        "a",
        "b",
        "c",
        "d",
        "e",
    ]
    assert response.recommendations[0].confidence == 0.9
    assert "ready" in response.recommendations[0].reason
    assert "0.9000" in response.recommendations[0].reason
    assert deterministic_recommendations(results) == response


def test_deterministic_explanation_uses_only_finding_statement_and_evidence():
    finding = {
        "id": "dataset_shape",
        "statement": "Dataset contains 10 rows.",
        "evidence": {"row_count": 10, "note": "computed"},
        "unrelated": "ignored",
    }

    response = deterministic_explanation(finding)

    assert response.finding_id == "dataset_shape"
    assert "Dataset contains 10 rows." in response.explanation
    assert "row_count=10" in response.explanation
    assert "note=computed" in response.explanation
    assert "ignored" not in response.explanation
    assert "not causal" in response.caution
    assert deterministic_explanation(finding) == response
