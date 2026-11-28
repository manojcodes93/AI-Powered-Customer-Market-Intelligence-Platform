from collections.abc import Callable

from src.core.profiling import DatasetProfile
from src.domains.base import DomainAdapter

Context = dict[str, object]
StepFunction = Callable[[Context], Context]


class AdapterRegistry:
    """Store and query domain adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, DomainAdapter] = {}

    def register(self, adapter: DomainAdapter) -> None:
        """Register an adapter by its unique name."""
        if adapter.name in self._adapters:
            raise ValueError(f"Adapter already registered: {adapter.name}")
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> DomainAdapter:
        """Return an adapter by name."""
        if name not in self._adapters:
            raise KeyError(f"Unknown adapter: {name}")
        return self._adapters[name]

    def all(self) -> tuple[DomainAdapter, ...]:
        """Return all registered adapters."""
        return tuple(self._adapters.values())

    def detected(self, profile: DatasetProfile) -> tuple[DomainAdapter, ...]:
        """Return adapters whose detect rule matches a profile."""
        return tuple(adapter for adapter in self.all() if adapter.detect(profile))


class TaskRegistry:
    """Store approved task names and their owning domains."""

    def __init__(self) -> None:
        self._tasks: dict[str, str] = {}

    def register(self, task_name: str, domain: str) -> None:
        """Register a task name for a domain."""
        if task_name in self._tasks:
            raise ValueError(f"Task already registered: {task_name}")
        self._tasks[task_name] = domain

    def domain_for(self, task_name: str) -> str:
        """Return the domain that owns a task."""
        if task_name not in self._tasks:
            raise KeyError(f"Unknown task: {task_name}")
        return self._tasks[task_name]

    def all(self) -> dict[str, str]:
        """Return a copy of registered task names and domains."""
        return dict(self._tasks)


class StepRegistry:
    """Store callable pipeline steps."""

    def __init__(self) -> None:
        self._steps: dict[str, StepFunction] = {}

    def register(self, name: str, function: StepFunction) -> None:
        """Register a pipeline step function."""
        if name in self._steps:
            raise ValueError(f"Step already registered: {name}")
        self._steps[name] = function

    def get(self, name: str) -> StepFunction:
        """Return a pipeline step function."""
        if name not in self._steps:
            raise KeyError(f"Unknown pipeline step: {name}")
        return self._steps[name]

    def all(self) -> tuple[str, ...]:
        """Return all registered step names."""
        return tuple(self._steps)
