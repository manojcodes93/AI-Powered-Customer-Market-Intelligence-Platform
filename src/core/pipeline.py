from collections.abc import Mapping
from dataclasses import dataclass, field

from src.core.registry import Context, StepRegistry


@dataclass(frozen=True)
class PipelineSpec:
    """Approved sequence of generic steps for one task."""

    name: str
    domain: str
    task: str
    steps: tuple[str, ...]
    approved: bool = False
    parameters: Mapping[str, object] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Outputs and execution record for one pipeline run."""

    spec: PipelineSpec
    context: Context
    executed_steps: list[str] = field(default_factory=list)


class PipelineRunner:
    """Execute only approved pipeline specs using registered steps."""

    def __init__(self, steps: StepRegistry) -> None:
        self._steps = steps

    def validate(self, spec: PipelineSpec) -> None:
        """Check approval and step availability before execution."""
        if not spec.approved:
            raise PermissionError("PipelineSpec must be approved before execution.")
        for step in spec.steps:
            self._steps.get(step)

    def run(self, spec: PipelineSpec, context: Context | None = None) -> PipelineResult:
        """Execute an approved pipeline spec against a context dictionary."""
        self.validate(spec)
        current: Context = dict(context or {})
        current.update(spec.parameters)
        result = PipelineResult(spec=spec, context=current)

        for step in spec.steps:
            current = self._steps.get(step)(current)
            result.executed_steps.append(step)

        result.context = current
        return result
