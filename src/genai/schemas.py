"""Structured response schemas for grounded MarketMind assistance."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IntentName(str, Enum):
    PROFILE = "profile"
    QUALITY = "quality"
    RECOMMEND_APPLICATIONS = "recommend_applications"
    EXPLAIN_FINDING = "explain_finding"
    EXECUTE_REQUEST = "execute_request"
    GENERAL = "general"


class IntentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentName
    confidence: float = Field(ge=0, le=1)
    rationale: str


class RecommendationItem(BaseModel):
    application_id: str
    reason: str
    confidence: float = Field(ge=0, le=1)


class RecommendationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommendations: list[RecommendationItem]


class ExplanationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str | None
    explanation: str
    caution: str


class AssistantResponse(BaseModel):
    answer: str
    intent: IntentName
    recommendations: list[RecommendationItem] = []
    sources: list[str] = []
    mode: Literal["live", "fallback"]
    warnings: list[str] = []
