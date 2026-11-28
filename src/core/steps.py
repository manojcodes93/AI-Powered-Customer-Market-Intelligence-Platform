from src.analysis.reports import build_eda_report
from src.core.profiling import profile_dataframe
from src.core.registry import StepRegistry
from src.data.cleaner import clean_dataframe


def profile_step(context: dict[str, object]) -> dict[str, object]:
    """Profile the current frame and store the generic profile."""
    frame = context["frame"]
    name = str(context.get("name", "dataset"))
    context["profile"] = profile_dataframe(frame, name=name)
    return context


def eda_step(context: dict[str, object]) -> dict[str, object]:
    """Build a generic EDA report for the current frame."""
    frame = context["frame"]
    name = str(context.get("name", "dataset"))
    context["eda_report"] = build_eda_report(frame, name=name)
    return context


def clean_step(context: dict[str, object]) -> dict[str, object]:
    """Apply generic cleaning to the current frame."""
    frame = context["frame"]
    cleaned, report = clean_dataframe(frame)
    context["frame"] = cleaned
    context["cleaning_report"] = report
    return context


def default_step_registry() -> StepRegistry:
    """Return a registry with the approved generic pipeline steps."""
    registry = StepRegistry()
    registry.register("profile", profile_step)
    registry.register("eda_report", eda_step)
    registry.register("clean", clean_step)
    return registry
