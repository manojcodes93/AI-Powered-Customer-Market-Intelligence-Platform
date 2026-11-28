import pytest

from src.core.profiling import DatasetProfile
from src.core.registry import AdapterRegistry, StepRegistry, TaskRegistry
from src.domains.base import TaskCandidate


class DummyAdapter:
    def __init__(self, name: str, detected: bool = True) -> None:
        self.name = name
        self._detected = detected

    def detect(self, profile: DatasetProfile) -> bool:
        return self._detected

    def recommend_tasks(self, profile: DatasetProfile) -> list[TaskCandidate]:
        return []

    def build_feature_specs(self, profile: DatasetProfile) -> list:
        return []

    def evaluation_rules(self) -> dict:
        return {}

    def execution_boundary(self) -> str:
        return "test adapter"


@pytest.fixture
def profile() -> DatasetProfile:
    return DatasetProfile(name="sample", row_count=1, column_count=1)


def test_adapter_registry_register_get_and_all(profile):
    registry = AdapterRegistry()
    adapter = DummyAdapter("alpha")

    registry.register(adapter)

    assert registry.get("alpha") is adapter
    assert registry.all() == (adapter,)
    assert registry.detected(profile) == (adapter,)


def test_adapter_registry_ignores_non_detected_adapters(profile):
    registry = AdapterRegistry()
    registry.register(DummyAdapter("alpha", detected=False))

    assert registry.detected(profile) == ()


def test_adapter_registry_rejects_duplicate_names():
    registry = AdapterRegistry()
    registry.register(DummyAdapter("alpha"))

    with pytest.raises(ValueError):
        registry.register(DummyAdapter("alpha"))


def test_adapter_registry_rejects_unknown_names():
    with pytest.raises(KeyError):
        AdapterRegistry().get("missing")


def test_task_registry_stores_task_domains():
    registry = TaskRegistry()

    registry.register("segmentation", "commerce")

    assert registry.domain_for("segmentation") == "commerce"
    assert registry.all() == {"segmentation": "commerce"}


def test_task_registry_rejects_duplicates_and_unknown_tasks():
    registry = TaskRegistry()
    registry.register("segmentation", "commerce")

    with pytest.raises(ValueError):
        registry.register("segmentation", "banking")
    with pytest.raises(KeyError):
        registry.domain_for("forecasting")


def test_step_registry_stores_steps():
    registry = StepRegistry()
    step = lambda context: context

    registry.register("noop", step)

    assert registry.get("noop") is step
    assert registry.all() == ("noop",)


def test_step_registry_rejects_duplicates_and_unknown_steps():
    registry = StepRegistry()
    registry.register("noop", lambda context: context)

    with pytest.raises(ValueError):
        registry.register("noop", lambda context: context)
    with pytest.raises(KeyError):
        registry.get("missing")


def test_profile_fixture_is_generic(profile):
    assert isinstance(profile, DatasetProfile)
    assert profile.name == "sample"
