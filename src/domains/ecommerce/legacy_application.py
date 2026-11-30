from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.reports import build_eda_report
from src.core.artifacts import ARTIFACT_ROOT, save_dataframe, save_json
from src.core.profiling import DatasetProfile, merge_profiles, profile_dataframe
from src.core.registry import AdapterRegistry
from src.data.loader import load_csv_directory
from src.domains.banking.adapter import BankingAdapter
from src.domains.base import TaskCandidate
from src.domains.ecommerce.adapter import EcommerceAdapter
from src.domains.ecommerce.tasks import clean_tables, orders_with_customer_key
from src.domains.ecommerce.features import (
    CHURN_FEATURE_COLUMNS,
    SEGMENTATION_FEATURE_COLUMNS,
    build_churn_panel,
    build_daily_revenue,
    build_forecast_features,
    build_segmentation_features,
)
from src.genai.interpreter import InterpretationResult, interpret_artifacts
from src.models.churn import save_churn_artifacts, train_churn_model
from src.models.forecasting import save_forecast_artifacts, train_forecast_model
from src.models.nlp import save_sentiment_artifacts, train_sentiment_model
from src.models.segmentation import fit_segmentation, save_segmentation_artifacts


@dataclass
class WorkflowResult:
    """Profile, recommendations, metrics, and local artifacts for one run."""

    profile: DatasetProfile
    candidates: list[TaskCandidate]
    metrics: dict[str, dict[str, Any]]
    artifacts: dict[str, str]
    interpretations: dict[str, InterpretationResult]


def _registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register(EcommerceAdapter())
    registry.register(BankingAdapter())
    return registry


def _save_eda_artifacts(
    tables: dict[str, pd.DataFrame],
    *,
    root: Path,
) -> dict[str, str]:
    report = build_eda_report(tables["olist_orders_dataset"], name="olist_orders_dataset")
    return {
        "eda_numeric": str(
            save_dataframe(report.summary.numeric, "numeric.csv", subdirectory="eda", root=root)
        ),
        "eda_missing": str(
            save_dataframe(report.summary.missing, "missing.csv", subdirectory="eda", root=root)
        ),
    }


def run_workflow_from_frames(
    frames: dict[str, pd.DataFrame],
    *,
    artifact_root: Path = ARTIFACT_ROOT,
) -> WorkflowResult:
    """Run the legacy end-to-end workflow against loaded Olist tables."""
    tables = clean_tables(frames)
    profiles = [
        profile_dataframe(frame, name=name) for name, frame in tables.items()
    ]
    profile = merge_profiles(profiles, name="marketmind_workflow")
    candidates = [
        candidate
        for adapter in _registry().detected(profile)
        for candidate in adapter.recommend_tasks(profile)
    ]

    required = {
        "olist_orders_dataset",
        "olist_customers_dataset",
        "olist_order_items_dataset",
        "olist_order_reviews_dataset",
    }
    missing = sorted(required - set(tables))
    if missing:
        raise ValueError(f"Missing required tables: {', '.join(missing)}")

    artifacts: dict[str, str] = _save_eda_artifacts(tables, root=artifact_root)
    metrics: dict[str, dict[str, Any]] = {}

    orders = orders_with_customer_key(tables)
    items = tables["olist_order_items_dataset"]
    reviews = tables["olist_order_reviews_dataset"]

    segmentation = fit_segmentation(
        build_segmentation_features(orders, items),
        feature_columns=SEGMENTATION_FEATURE_COLUMNS,
        customer_column="customer_unique_id",
    )
    metrics["segmentation"] = segmentation.metrics
    for key, path in save_segmentation_artifacts(segmentation, root=artifact_root).items():
        artifacts[f"segmentation_{key}"] = path

    churn_dataset = build_churn_panel(
        tables["olist_orders_dataset"],
        tables["olist_customers_dataset"],
        items=items,
    )
    churn = train_churn_model(churn_dataset, feature_columns=CHURN_FEATURE_COLUMNS)
    metrics["churn"] = churn.metrics
    for key, path in save_churn_artifacts(churn, root=artifact_root).items():
        artifacts[f"churn_{key}"] = path

    revenue = build_daily_revenue(orders, items)
    forecast = train_forecast_model(build_forecast_features(revenue))
    metrics["forecasting"] = forecast.metrics
    for key, path in save_forecast_artifacts(forecast, root=artifact_root).items():
        artifacts[f"forecasting_{key}"] = path

    sentiment = train_sentiment_model(reviews)
    metrics["review_sentiment"] = sentiment.metrics
    for key, path in save_sentiment_artifacts(sentiment, root=artifact_root).items():
        artifacts[f"review_sentiment_{key}"] = path

    interpretations: dict[str, InterpretationResult] = {}
    for task in ("segmentation", "churn", "forecasting", "review_sentiment"):
        path = artifacts[f"{task}_metrics"] if f"{task}_metrics" in artifacts else None
        if path is None:
            path = str(artifact_root / task / "metrics.json")
        interpretation = interpret_artifacts([path], task_name=task)
        interpretations[task] = interpretation
        artifacts[f"{task}_interpretation"] = str(
            save_json(
                asdict(interpretation),
                "interpretation.json",
                subdirectory=task,
                root=artifact_root,
            )
        )

    return WorkflowResult(
        profile=profile,
        candidates=candidates,
        metrics=metrics,
        artifacts=artifacts,
        interpretations=interpretations,
    )


def run_full_workflow(
    *,
    raw_directory: str | Path = "data/raw/olist",
    artifact_root: Path = ARTIFACT_ROOT,
) -> WorkflowResult:
    """Load the optional Olist CSV directory and run the legacy workflow."""
    frames = load_csv_directory(raw_directory)
    return run_workflow_from_frames(frames, artifact_root=artifact_root)
