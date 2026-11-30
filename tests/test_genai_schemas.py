import pytest
from pydantic import ValidationError

from src.genai.schemas import (
    AssistantResponse,
    ExplanationResponse,
    IntentName,
    IntentResponse,
    RecommendationItem,
    RecommendationResponse,
)


def test_intent_response_rejects_extra_fields():
    with pytest.raises(ValidationError):
        IntentResponse(
            intent=IntentName.GENERAL,
            confidence=0.7,
            rationale="Understood.",
            unexpected="value",
        )


def test_confidence_values_must_stay_between_zero_and_one():
    with pytest.raises(ValidationError):
        IntentResponse(
            intent=IntentName.GENERAL,
            confidence=1.1,
            rationale="Understood.",
        )
    with pytest.raises(ValidationError):
        RecommendationItem(
            application_id="data_quality",
            reason="Grounded reason.",
            confidence=-0.1,
        )


def test_recommendation_response_rejects_extra_fields():
    with pytest.raises(ValidationError):
        RecommendationResponse(recommendations=[], source="groq")


def test_explanation_response_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ExplanationResponse(
            finding_id="dataset_shape",
            explanation="Computed statement.",
            caution="Only artifacts.",
            invented_metric=1,
        )


def test_assistant_response_defaults_and_mode_validation():
    response = AssistantResponse(
        answer="Computed answer.",
        intent=IntentName.GENERAL,
        mode="fallback",
    )
    assert response.recommendations == []
    assert response.sources == []
    assert response.warnings == []

    with pytest.raises(ValidationError):
        AssistantResponse(
            answer="Computed answer.",
            intent=IntentName.GENERAL,
            mode="unknown",
        )
