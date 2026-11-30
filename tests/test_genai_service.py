from typing import Any

from src.genai.schemas import (
    AssistantResponse,
    ExplanationResponse,
    IntentName,
    IntentResponse,
    RecommendationResponse,
)
from src.genai.service import GenAIService

ROW_TOKEN = "UNIQUE_ROW_TOKEN_7F3A"

CONTEXT = {
    "schema": {"columns": [{"name": "amount", "original_name": "Amount"}]},
    "eda": {"metrics": {"quality_score": 88.5}},
    "artifacts": {"data_quality": {"metrics": {"rows": 100}}},
    "raw_rows": [{"amount": ROW_TOKEN}],
    "data": [ROW_TOKEN],
}


class RecordingClient:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.calls: list[tuple[type[Any], str, str, bool]] = []

    def complete_json(
        self,
        schema: type[Any],
        system_prompt: str,
        user_prompt: str,
        *,
        allow_live: bool = False,
    ) -> dict[str, Any]:
        self.calls.append((schema, system_prompt, user_prompt, allow_live))
        payload = self.responses.get(schema.__name__)
        if isinstance(payload, Exception):
            raise payload
        if payload is None:
            raise AssertionError(f"No response configured for {schema.__name__}")
        return payload


def _intent(intent: IntentName, rationale: str, confidence: float = 0.9) -> dict[str, Any]:
    return {
        "intent": intent.value,
        "confidence": confidence,
        "rationale": rationale,
    }


def test_live_disabled_never_calls_client():
    client = RecordingClient({})
    service = GenAIService(client)

    response = service.ask("hello", CONTEXT, allow_live=False)

    assert client.calls == []
    assert response.mode == "fallback"
    assert response.intent == IntentName.GENERAL
    assert "disabled" in response.warnings[0].lower()


def test_invalid_live_json_falls_back():
    client = RecordingClient({"IntentResponse": ValueError("invalid json")})
    service = GenAIService(client)

    response = service.ask("hello", CONTEXT, allow_live=True)

    assert response.mode == "fallback"
    assert len(client.calls) == 1
    assert "rejected" in response.warnings[0].lower()


def test_ungrounded_live_response_falls_back():
    client = RecordingClient(
        {
            "IntentResponse": _intent(
                IntentName.GENERAL,
                "Uses FAKE_COLUMN_999 and metric 999999.",
            )
        }
    )
    service = GenAIService(client)

    response = service.ask("hello", CONTEXT, allow_live=True)

    assert response.mode == "fallback"
    assert len(client.calls) == 1


def test_successful_live_call_returns_live_mode_without_raw_rows():
    client = RecordingClient(
        {
            "IntentResponse": _intent(
                IntentName.GENERAL,
                "Request understood from supplied artifacts.",
            )
        }
    )
    service = GenAIService(client)

    response = service.ask("hello", CONTEXT, allow_live=True)

    assert isinstance(response, AssistantResponse)
    assert response.mode == "live"
    assert response.intent == IntentName.GENERAL
    assert response.answer == "Request understood from supplied artifacts."
    assert response.warnings == []
    assert all(call[3] is True for call in client.calls)
    assert all(ROW_TOKEN not in call[2] for call in client.calls)


def test_live_recommendations_are_grounded_and_sanitized():
    compatibility_results = [
        {
            "application_id": "classification",
            "status": "READY",
            "score": 0.91,
        }
    ]
    client = RecordingClient(
        {
            "IntentResponse": _intent(
                IntentName.RECOMMEND_APPLICATIONS,
                "Recommend an application.",
            ),
            "RecommendationResponse": {
                "recommendations": [
                    {
                        "application_id": "classification",
                        "reason": "Status ready with compatibility score 0.91.",
                        "confidence": 0.91,
                    }
                ]
            },
        }
    )
    service = GenAIService(client)

    response = service.ask(
        "Recommend an application",
        CONTEXT,
        compatibility_results=compatibility_results,
        allow_live=True,
    )

    assert response.mode == "live"
    assert response.intent == IntentName.RECOMMEND_APPLICATIONS
    assert [item.application_id for item in response.recommendations] == [
        "classification"
    ]
    assert len(client.calls) == 2
    assert all(ROW_TOKEN not in call[2] for call in client.calls)


def test_live_recommendation_confidence_cannot_come_from_llm():
    compatibility_results = [
        {
            "application_id": "classification",
            "status": "READY",
            "score": 0.91,
        }
    ]
    client = RecordingClient(
        {
            "IntentResponse": _intent(
                IntentName.RECOMMEND_APPLICATIONS,
                "Recommend an application.",
            ),
            "RecommendationResponse": {
                "recommendations": [
                    {
                        "application_id": "classification",
                        "reason": "Invented confidence.",
                        "confidence": 0.99,
                    }
                ]
            },
        }
    )
    service = GenAIService(client)

    response = service.ask(
        "Recommend an application",
        CONTEXT,
        compatibility_results=compatibility_results,
        allow_live=True,
    )

    assert response.mode == "fallback"
    assert [item.application_id for item in response.recommendations] == [
        "classification"
    ]
    assert response.recommendations[0].confidence == 0.91


def test_live_explanation_uses_finding_context_without_raw_rows():
    finding = {
        "id": "dataset_shape",
        "statement": "Column amount has 10 rows.",
        "evidence": {"row_count": 10},
    }
    client = RecordingClient(
        {
            "IntentResponse": _intent(
                IntentName.EXPLAIN_FINDING,
                "Explain the finding.",
            ),
            "ExplanationResponse": {
                "finding_id": "dataset_shape",
                "explanation": "Column amount has 10 rows. Evidence: row_count=10.",
                "caution": "Only computed artifacts were used.",
            },
        }
    )
    service = GenAIService(client)

    response = service.ask(
        "Explain the finding",
        CONTEXT,
        finding=finding,
        allow_live=True,
    )

    assert response.mode == "live"
    assert response.intent == IntentName.EXPLAIN_FINDING
    assert "Column amount has 10 rows." in response.answer
    assert len(client.calls) == 2
    assert all(ROW_TOKEN not in call[2] for call in client.calls)
