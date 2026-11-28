from src.core.profiling import DatasetProfile
from src.core.registry import AdapterRegistry
from src.domains.base import TaskCandidate


class TaskRecommender:
    """Combine domain-adapter rules into a ranked task list."""

    def __init__(self, adapters: AdapterRegistry) -> None:
        self._adapters = adapters

    def recommend_all(self, profile: DatasetProfile) -> list[TaskCandidate]:
        """Return every candidate from adapters that detect the profile."""
        candidates = [
            candidate
            for adapter in self._adapters.detected(profile)
            for candidate in adapter.recommend_tasks(profile)
        ]
        return sorted(
            candidates,
            key=lambda candidate: (-candidate.confidence, candidate.domain, candidate.name),
        )

    def recommend(self, profile: DatasetProfile) -> list[TaskCandidate]:
        """Return candidates whose required columns are present."""
        return [candidate for candidate in self.recommend_all(profile) if not candidate.missing_columns]
