import pytest

from src.core.pipeline import PipelineSpec, PipelineRunner
from src.core.registry import StepRegistry


def add_one(context):
    updated = dict(context)
    updated["value"] = int(updated["value"]) + 1
    return updated


def double(context):
    updated = dict(context)
    updated["value"] = int(updated["value"]) * 2
    return updated


@pytest.fixture
def steps() -> StepRegistry:
    registry = StepRegistry()
    registry.register("add_one", add_one)
    registry.register("double", double)
    return registry


def test_runner_executes_approved_pipeline_in_order(steps):
    spec = PipelineSpec(
        name="demo_pipeline",
        domain="demo",
        task="demo_task",
        steps=("add_one", "double"),
        approved=True,
        parameters={"value": 3},
    )

    result = PipelineRunner(steps).run(spec)

    assert result.executed_steps == ["add_one", "double"]
    assert result.context["value"] == 8
    assert result.spec is spec


def test_runner_rejects_unapproved_pipeline(steps):
    spec = PipelineSpec(
        name="blocked",
        domain="demo",
        task="demo_task",
        steps=("add_one",),
    )

    with pytest.raises(PermissionError):
        PipelineRunner(steps).run(spec)


def test_runner_rejects_unknown_step_before_execution(steps):
    spec = PipelineSpec(
        name="invalid",
        domain="demo",
        task="demo_task",
        steps=("add_one", "missing"),
        approved=True,
        parameters={"value": 3},
    )

    with pytest.raises(KeyError):
        PipelineRunner(steps).run(spec)


def test_runner_merges_initial_context_with_parameters(steps):
    spec = PipelineSpec(
        name="context_merge",
        domain="demo",
        task="demo_task",
        steps=("add_one",),
        approved=True,
        parameters={"value": 10},
    )

    result = PipelineRunner(steps).run(spec, context={"source": "fixture", "value": 1})

    assert result.context["source"] == "fixture"
    assert result.context["value"] == 11


def test_runner_validate_checks_approval_and_steps(steps):
    spec = PipelineSpec(
        name="validated",
        domain="demo",
        task="demo_task",
        steps=("double",),
        approved=True,
    )

    PipelineRunner(steps).validate(spec)
