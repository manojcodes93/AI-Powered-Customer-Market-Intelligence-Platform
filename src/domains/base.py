from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.core.profiling import DatasetProfile


@dataclass(frozen=True)
class EvaluationRule:
    """Split strategy and metrics for one task."""

    split_strategy: str
    metrics: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSpec:
    """Declaration of a domain feature using source column names."""

    name: str
    source_columns: tuple[str, ...]
    transformation: str


@dataclass(frozen=True)
class TaskCandidate:
    """Rule-based task suggestion produced by a domain adapter."""

    name: str
    domain: str
    confidence: float
    required_columns: tuple[str, ...]
    missing_columns: tuple[str, ...]
    rationale: str
    split_strategy: str
    metrics: tuple[str, ...]
    parameters: Mapping[str, Any] = field(default_factory=dict)


class DomainAdapter(Protocol):
    """Interface implemented by every domain adapter."""

    name: str

    def detect(self, profile: DatasetProfile) -> bool:
        """Return whether the profile matches this domain."""
        ...

    def recommend_tasks(self, profile: DatasetProfile) -> list[TaskCandidate]:
        """Return rule-based task candidates for the profile."""
        ...

    def build_feature_specs(self, profile: DatasetProfile) -> list[FeatureSpec]:
        """Declare features needed by recommended tasks."""
        ...

    def evaluation_rules(self) -> Mapping[str, EvaluationRule]:
        """Return evaluation rules keyed by task name."""
        ...

    def execution_boundary(self) -> str:
        """Describe what this adapter may and may not execute."""
        ...
