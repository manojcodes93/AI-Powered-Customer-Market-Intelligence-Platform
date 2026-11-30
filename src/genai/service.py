"""Grounded assistant service with deterministic fallback and no default live calls."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from src.genai.client import GroqClient
from src.genai.fallback import (
    deterministic_explanation,
    deterministic_intent,
    deterministic_recommendations,
)
from src.genai.prompts import build_system_prompt, build_user_prompt, sanitize_context
from src.genai.schemas import (
    AssistantResponse,
    ExplanationResponse,
    IntentName,
    IntentResponse,
    RecommendationItem,
    RecommendationResponse,
)
from src.genai.validation import parse_model_json, validate_grounding

_DISABLED_REASON = "Live Groq calls are disabled; returning deterministic fallback."
_REJECTED_REASON = "Live Groq response was rejected; returning deterministic fallback."


def _as_model(payload: Any, schema: type[BaseModel]) -> BaseModel:
    if isinstance(payload, schema):
        return payload
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="json")
    return parse_model_json(json.dumps(payload, sort_keys=True, default=str), schema)


class GenAIService:
    """Answer questions with grounded Groq output or deterministic fallback."""

    def __init__(self, client: GroqClient | None = None) -> None:
        self.client = client

    def _get_client(self) -> GroqClient:
        if self.client is None:
            self.client = GroqClient()
        return self.client

    def _sources(self, context: dict[str, Any], *, fallback: bool = False) -> list[str]:
        sources = [
            key
            for key in (
                "schema",
                "eda",
                "artifacts",
                "compatibility_results",
                "finding",
            )
            if key in context
        ]
        if not sources:
            sources = ["computed_artifacts"]
        if fallback:
            return ["deterministic_fallback", *sources]
        return sources

    def _fallback(
        self,
        question: str,
        context: dict[str, Any],
        compatibility_results: list[dict[str, Any]] | None,
        finding: dict[str, Any] | None,
        reason: str,
    ) -> AssistantResponse:
        intent = deterministic_intent(question)
        recommendations = deterministic_recommendations(
            compatibility_results or []
        ).recommendations

        if finding is not None:
            answer = deterministic_explanation(finding).explanation
            chosen_intent = (
                IntentName.EXPLAIN_FINDING
                if intent.intent == IntentName.GENERAL
                else intent.intent
            )
        elif compatibility_results:
            answer = (
                "Deterministic recommendations were produced from computed "
                "compatibility results."
            )
            chosen_intent = (
                IntentName.RECOMMEND_APPLICATIONS
                if intent.intent == IntentName.GENERAL
                else intent.intent
            )
        else:
            answer = intent.rationale
            chosen_intent = intent.intent

        return AssistantResponse(
            answer=answer,
            intent=chosen_intent,
            recommendations=recommendations,
            sources=self._sources(context, fallback=True),
            mode="fallback",
            warnings=[reason],
        )

    def ask(
        self,
        question: str,
        context: dict[str, Any],
        *,
        compatibility_results: list[dict[str, Any]] | None = None,
        finding: dict[str, Any] | None = None,
        allow_live: bool = False,
    ) -> AssistantResponse:
        """Return grounded assistance, falling back to computed deterministic output."""
        fallback = self._fallback(
            question,
            context,
            compatibility_results,
            finding,
            _DISABLED_REASON if not allow_live else _REJECTED_REASON,
        )
        if not allow_live:
            return fallback

        try:
            client = self._get_client()
            system_prompt = build_system_prompt()
            base_context = sanitize_context(context)

            intent_payload = client.complete_json(
                IntentResponse,
                system_prompt,
                build_user_prompt(question, base_context),
                allow_live=True,
            )
            intent = _as_model(intent_payload, IntentResponse)
            if not validate_grounding(intent, base_context).is_grounded:
                raise ValueError("Ungrounded intent response.")

            if intent.intent == IntentName.RECOMMEND_APPLICATIONS:
                recommendation_context = sanitize_context(
                    {
                        **base_context,
                        "compatibility_results": compatibility_results or [],
                    }
                )
                payload = client.complete_json(
                    RecommendationResponse,
                    system_prompt,
                    build_user_prompt(question, recommendation_context),
                    allow_live=True,
                )
                recommendation_response = _as_model(payload, RecommendationResponse)
                if not validate_grounding(
                    recommendation_response, recommendation_context
                ).is_grounded:
                    raise ValueError("Ungrounded recommendation response.")
                trusted = {
                    item.application_id: item
                    for item in deterministic_recommendations(
                        compatibility_results or []
                    ).recommendations
                }
                recommendations = []
                for item in recommendation_response.recommendations:
                    deterministic_item = trusted.get(str(item.application_id))
                    if deterministic_item is None:
                        continue
                    recommendations.append(
                        RecommendationItem(
                            application_id=deterministic_item.application_id,
                            reason=f"{deterministic_item.reason} {item.reason}".strip(),
                            confidence=deterministic_item.confidence,
                        )
                    )
                if not recommendations:
                    recommendations = list(trusted.values())
                answer = "Live recommendations are based on computed compatibility results."
            elif intent.intent == IntentName.EXPLAIN_FINDING:
                if finding is None:
                    raise ValueError("Finding is required for an explanation.")
                explanation_context = sanitize_context({**base_context, "finding": finding})
                payload = client.complete_json(
                    ExplanationResponse,
                    system_prompt,
                    build_user_prompt(question, explanation_context),
                    allow_live=True,
                )
                explanation_response = _as_model(payload, ExplanationResponse)
                if not validate_grounding(
                    explanation_response, explanation_context
                ).is_grounded:
                    raise ValueError("Ungrounded explanation response.")
                answer = explanation_response.explanation
                recommendations = []
            else:
                answer = intent.rationale
                recommendations = []

            return AssistantResponse(
                answer=answer,
                intent=intent.intent,
                recommendations=recommendations,
                sources=self._sources(context),
                mode="live",
                warnings=[],
            )
        except Exception:
            fallback.warnings = [_REJECTED_REASON]
            return fallback
