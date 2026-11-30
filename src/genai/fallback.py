"""Deterministic fallback responses computed without Groq."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from src.genai.schemas import (
    ExplanationResponse,
    IntentName,
    IntentResponse,
    RecommendationItem,
    RecommendationResponse,
)

_INTENT_RULES: tuple[tuple[IntentName, tuple[str, ...]], ...] = (
    (
        IntentName.EXECUTE_REQUEST,
        ("run", "execute", "train", "fit", "start"),
    ),
    (
        IntentName.RECOMMEND_APPLICATIONS,
        (
            "recommend",
            "recommendation",
            "recommendations",
            "application",
            "applications",
            "suitable",
            "suggest",
            "what can",
        ),
    ),
    (
        IntentName.EXPLAIN_FINDING,
        ("explain", "finding", "findings", "interpret", "why"),
    ),
    (
        IntentName.QUALITY,
        ("quality", "missing", "duplicate", "null", "completeness"),
    ),
    (
        IntentName.PROFILE,
        ("profile", "schema", "column", "columns", "dataset", "overview", "describe"),
    ),
)


def deterministic_intent(question: str) -> IntentResponse:
    """Classify intent from stable keyword rules."""
    normalized = str(question).lower()
    matches_by_intent: list[tuple[IntentName, list[str]]] = []
    for intent, keywords in _INTENT_RULES:
        matches = [
            keyword
            for keyword in keywords
            if re.search(rf"\b{re.escape(keyword)}\b", normalized)
        ]
        matches_by_intent.append((intent, matches))

    best_intent = IntentName.GENERAL
    best_matches: list[str] = []
    best_count = 0
    for intent, matches in matches_by_intent:
        if len(matches) > best_count:
            best_intent = intent
            best_matches = matches
            best_count = len(matches)

    if best_count == 0:
        return IntentResponse(
            intent=IntentName.GENERAL,
            confidence=0.6,
            rationale="No recognized analytical keyword was found.",
        )

    confidence = min(0.9, 0.7 + 0.1 * (best_count - 1))
    return IntentResponse(
        intent=best_intent,
        confidence=confidence,
        rationale=f"Matched keywords: {', '.join(best_matches)}.",
    )


def _status_value(raw: Any) -> str:
    value = getattr(raw, "value", raw)
    return str(value).strip().lower()


def deterministic_recommendations(
    compatibility_results: list[dict[str, Any]],
) -> RecommendationResponse:
    """Rank eligible applications using supplied deterministic scores only."""
    eligible: list[tuple[float, str, str, list[str]]] = []
    for result in compatibility_results or []:
        if not isinstance(result, Mapping):
            continue
        status = _status_value(result.get("status", ""))
        if status not in {"ready", "limited"}:
            continue
        application_id = str(
            result.get("application_id") or result.get("id") or ""
        ).strip()
        if not application_id:
            continue
        try:
            score = float(result.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))
        evidence: list[str] = []
        for key in ("reasons", "warnings"):
            values = result.get(key)
            if isinstance(values, (list, tuple)):
                evidence.extend(str(value) for value in values[:2])
        eligible.append((score, application_id, status, evidence))

    eligible.sort(key=lambda item: (-item[0], item[1]))
    recommendations = [
        RecommendationItem(
            application_id=application_id,
            reason=(
                f"Status {status} with compatibility score {score:.4f}. "
                + " ".join(evidence)
            ).strip(),
            confidence=score,
        )
        for score, application_id, status, evidence in eligible[:5]
    ]
    return RecommendationResponse(recommendations=recommendations)


def _display_evidence(value: Any) -> str:
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return str(value)


def deterministic_explanation(finding: dict[str, Any]) -> ExplanationResponse:
    """Explain a finding using only its statement and evidence values."""
    source = finding if isinstance(finding, Mapping) else {}
    statement = str(source.get("statement", "No finding statement was supplied."))
    evidence = source.get("evidence")
    if not isinstance(evidence, Mapping):
        evidence = {}

    details = ", ".join(
        f"{str(key)}={_display_evidence(value)}"
        for key, value in sorted(evidence.items(), key=lambda item: str(item[0]))
    )
    explanation = f"{statement} Evidence: {details}." if details else statement
    return ExplanationResponse(
        finding_id=None if source.get("id") is None else str(source.get("id")),
        explanation=explanation,
        caution=(
            "This explanation is based only on computed artifacts and is not causal "
            "unless the evidence proves it."
        ),
    )
