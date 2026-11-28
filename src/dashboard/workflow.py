from pathlib import Path

import pandas as pd

from src.core.pipeline import PipelineSpec, PipelineRunner
from src.core.profiling import DatasetProfile, merge_profiles, profile_dataframe
from src.core.registry import AdapterRegistry
from src.core.steps import default_step_registry
from src.domains.banking.adapter import BankingAdapter
from src.domains.base import TaskCandidate
from src.domains.ecommerce.adapter import EcommerceAdapter
from src.domains.ecommerce.cleaning import clean_ecommerce_dataset
from src.domains.ecommerce.features import (
    CHURN_FEATURE_COLUMNS,
    SEGMENTATION_FEATURE_COLUMNS,
    build_churn_panel,
    build_daily_revenue,
    build_forecast_features,
    build_segmentation_features,
)
from src.data.cleaner import clean_dataframe
from src.models.churn import train_churn_model
from src.models.forecasting import train_forecast_model
from src.models.nlp import train_sentiment_model
from src.models.segmentation import fit_segmentation

GENERIC_STEPS = ("profile", "eda_report", "clean")


def default_adapter_registry() -> AdapterRegistry:
    """Return the approved domain adapters."""
    registry = AdapterRegistry()
    registry.register(EcommerceAdapter())
    registry.register(BankingAdapter())
    return registry


def profile_uploaded_tables(frames: dict[str, pd.DataFrame]) -> DatasetProfile:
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
    """Return rule-based candidates from adapters that match the profile."""
    active = registry or default_adapter_registry()
    candidates = [
        candidate
        for adapter in active.detected(profile)
        for candidate in adapter.recommend_tasks(profile)
    ]
    return sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)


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


def run_generic_pipeline(frame: pd.DataFrame, *, name: str = "upload") -> dict[str, object]:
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


def clean_uploaded_tables(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean uploaded tables using domain rules keyed by file stem."""
    cleaned: dict[str, pd.DataFrame] = {}
    for name, frame in frames.items():
        stem = Path(name).stem
        result, _ = clean_ecommerce_dataset(stem, frame)
        cleaned[stem] = result
    return cleaned


def _require_tables(
    tables: dict[str, pd.DataFrame],
    required: tuple[str, ...],
) -> None:
    missing = [table for table in required if table not in tables]
    if missing:
        raise ValueError(f"Missing required tables: {', '.join(missing)}")


def _orders_with_customer_key(
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    _require_tables(tables, ("olist_orders_dataset", "olist_customers_dataset"))
    orders = tables["olist_orders_dataset"].copy()
    customers = tables["olist_customers_dataset"]
    mapping = customers[["customer_id", "customer_unique_id"]].drop_duplicates("customer_id")
    return orders.merge(mapping, on="customer_id", how="left")


def run_selected_task(task: str, frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Run one approved e-commerce task against uploaded tables."""
    tables = clean_uploaded_tables(frames)

    if task == "segmentation":
        orders = _orders_with_customer_key(tables)
        _require_tables(tables, ("olist_order_items_dataset",))
        features = build_segmentation_features(
            orders,
            tables["olist_order_items_dataset"],
        )
        result = fit_segmentation(
            features,
            feature_columns=SEGMENTATION_FEATURE_COLUMNS,
            customer_column="customer_unique_id",
        )
        return {"metrics": result.metrics, "tables": {"cluster_summary": result.cluster_summary}}

    if task == "churn":
        _require_tables(
            tables,
            ("olist_orders_dataset", "olist_customers_dataset", "olist_order_items_dataset"),
        )
        dataset = build_churn_panel(
            tables["olist_orders_dataset"],
            tables["olist_customers_dataset"],
            items=tables["olist_order_items_dataset"],
        )
        result = train_churn_model(dataset, feature_columns=CHURN_FEATURE_COLUMNS)
        return {"metrics": result.metrics, "tables": {"predictions": result.predictions}}

    if task == "forecasting":
        orders = _orders_with_customer_key(tables)
        _require_tables(tables, ("olist_order_items_dataset",))
        revenue = build_daily_revenue(orders, tables["olist_order_items_dataset"])
        features = build_forecast_features(revenue)
        result = train_forecast_model(features)
        return {"metrics": result.metrics, "tables": {"predictions": result.predictions}}

    if task == "review_sentiment":
        _require_tables(tables, ("olist_order_reviews_dataset",))
        result = train_sentiment_model(tables["olist_order_reviews_dataset"])
        return {"metrics": result.metrics, "tables": {"predictions": result.predictions}}

    raise ValueError(f"Unknown task: {task}")
