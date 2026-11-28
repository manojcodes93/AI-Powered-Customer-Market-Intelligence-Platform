import pytest

from src.core.profiling import DatasetProfile
from src.core.registry import AdapterRegistry
from src.core.recommender import TaskRecommender
from src.domains.base import TaskCandidate


class StaticAdapter:
    def __init__(self, name: str, detected: bool, candidates: list[TaskCandidate]) -> None:
        self.name = name
        self._detected = detected
        self._candidates = candidates

    def detect(self, profile: DatasetProfile) -> bool:
        return self._detected

    def recommend_tasks(self, profile: DatasetProfile) -> list[TaskCandidate]:
        return self._candidates

    def build_feature_specs(self, profile: DatasetProfile) -> list:
        return []

    def evaluation_rules(self) -> dict:
        return {}

    def execution_boundary(self) -> str:
        return "test adapter"


def make_candidate(name: str, confidence: float, missing_columns: tuple[str, ...] = ()) -> TaskCandidate:
    return TaskCandidate(
        name=name,
        domain="demo",
        confidence=confidence,
        required_columns=("id",),
        missing_columns=missing_columns,
        rationale="rule matched",
        split_strategy="time-based",
        metrics=("PR-AUC",),
    )


@pytest.fixture
def profile() -> DatasetProfile:
    return DatasetProfile(name="sample", row_count=1, column_count=1)


def test_recommend_all_sorts_by_confidence(profile):
    registry = AdapterRegistry()
    registry.register(
        StaticAdapter(
            "demo",
            True,
            [make_candidate("low", 0.4), make_candidate("high", 0.9)],
        )
    )
    recommender = TaskRecommender(registry)

    names = [candidate.name for candidate in recommender.recommend_all(profile)]

    assert names == ["high", "low"]


def test_recommend_excludes_candidates_with_missing_columns(profile):
    registry = AdapterRegistry()
    registry.register(
        StaticAdapter(
            "demo",
            True,
            [make_candidate("ready", 0.8), make_candidate("blocked", 0.7, ("amount",))],
        )
    )
    recommender = TaskRecommender(registry)

    names = [candidate.name for candidate in recommender.recommend(profile)]

    assert names == ["ready"]


def test_recommender_ignores_undetected_adapters(profile):
    registry = AdapterRegistry()
    registry.register(StaticAdapter("demo", False, [make_candidate("hidden", 0.9)]))
    recommender = TaskRecommender(registry)

    assert recommender.recommend_all(profile) == []


def test_recommender_without_adapters_returns_empty_list(profile):
    recommender = TaskRecommender(AdapterRegistry())

    assert recommender.recommend(profile) == []
