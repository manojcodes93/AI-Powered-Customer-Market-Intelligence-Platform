from pathlib import Path

from src.core.pipeline import PipelineSpec, PipelineRunner
from src.core.profiling import DatasetProfile, merge_profiles, profile_dataframe
from src.core.recommender import TaskRecommender
from src.core.registry import AdapterRegistry
from src.core.steps import default_step_registry
from src.domains.banking.adapter import BankingAdapter
from src.domains.base import TaskCandidate
from src.domains.ecommerce.adapter import EcommerceAdapter
from src.domains.ecommerce.tasks import clean_tables, run_task

GENERIC_STEPS = ("profile", "eda_report", "clean")
MAX_PREVIEW_ROWS = 1000


def default_adapter_registry() -> AdapterRegistry:
    """Return the approved domain adapters."""
    registry = AdapterRegistry()
    registry.register(EcommerceAdapter())
    registry.register(BankingAdapter())
    return registry


def profile_uploaded_tables(frames: dict[str, object]) -> DatasetProfile:
    """Profile all uploaded tables into one union profile."""
    profiles = [
        profile_dataframe(frame, name=name) for name, frame in frames.items()
    ]
    return merge_profiles(profiles, name="uploaded_collection")


def recommend_tasks(
    profile: DatasetProfile,
    *,
    registry: AdapterRegistry | None = None,
) -> list[TaskCandidate]:
    """Return executable candidates whose required columns are present."""
    active = registry or default_adapter_registry()
    return [
        candidate
        for candidate in TaskRecommender(active).recommend(profile)
        if candidate.parameters.get("execution_allowed", True)
    ]


def build_approved_spec(candidate: TaskCandidate) -> PipelineSpec:
    """Create an approved generic pipeline spec for one recommended task."""
    return PipelineSpec(
        name=candidate.name,
        domain=candidate.domain,
        task=candidate.name,
        steps=GENERIC_STEPS,
        approved=True,
        parameters={"name": candidate.name},
    )


def run_generic_pipeline(frame: object, *, name: str = "upload") -> dict[str, object]:
    """Run the approved profile, EDA, and cleaning steps."""
    spec = PipelineSpec(
        name=name,
        domain="generic",
        task="generic_preparation",
        steps=GENERIC_STEPS,
        approved=True,
        parameters={"name": name},
    )
    result = PipelineRunner(default_step_registry()).run(spec, {"frame": frame})
    return dict(result.context)


def clean_uploaded_tables(frames: dict[str, object]) -> dict[str, object]:
    """Clean uploaded tables using domain rules keyed by file stem."""
    return clean_tables(frames)


def preview_table(table: object, max_rows: int = MAX_PREVIEW_ROWS) -> object:
    """Limit dashboard result previews; full tables remain in local artifacts."""
    return table.head(max_rows)


def format_task_label(task: str) -> str:
    """Format an approved task name for dashboard display."""
    return task.replace("_", " ").title()


def scalar_metrics(metrics: dict[str, object]) -> dict[str, float]:
    """Flatten scalar metrics for compact dashboard cards."""
    result: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[key] = float(value)
        elif isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, (int, float)) and not isinstance(nested_value, bool):
                    result[f"{key}.{nested_key}"] = float(nested_value)
    return result


def run_selected_task(
    task: str,
    frames: dict[str, object],
    *,
    approved: bool = False,
    artifact_root: Path | None = None,
) -> dict[str, object]:
    """Run one explicitly approved task through the domain execution layer."""
    if artifact_root is None:
        return run_task(task, frames, approved=approved)
    return run_task(task, frames, approved=approved, artifact_root=artifact_root)
