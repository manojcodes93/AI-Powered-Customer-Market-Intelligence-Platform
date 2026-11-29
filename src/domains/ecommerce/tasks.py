from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.core.artifacts import ARTIFACT_ROOT, save_json
from src.domains.ecommerce.cleaning import clean_ecommerce_dataset
from src.domains.ecommerce.features import (
    CHURN_FEATURE_COLUMNS,
    SEGMENTATION_FEATURE_COLUMNS,
    build_churn_panel,
    build_daily_revenue,
    build_forecast_features,
    build_segmentation_features,
)
from src.genai.interpreter import interpret_artifacts
from src.models.churn import save_churn_artifacts, train_churn_model
from src.models.forecasting import save_forecast_artifacts, train_forecast_model
from src.models.nlp import save_sentiment_artifacts, train_sentiment_model
from src.models.segmentation import save_segmentation_artifacts, fit_segmentation

APPROVED_TASKS = frozenset(
    {"segmentation", "churn", "forecasting", "review_sentiment"}
)


def clean_tables(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean uploaded tables using Olist-specific rules keyed by file stem."""
    cleaned: dict[str, pd.DataFrame] = {}
    for name, frame in frames.items():
        stem = Path(name).stem
        result, _ = clean_ecommerce_dataset(stem, frame)
        cleaned[stem] = result
    return cleaned


def require_tables(tables: dict[str, pd.DataFrame], required: tuple[str, ...]) -> None:
    """Raise a clear error when required Olist tables are absent."""
    missing = [table for table in required if table not in tables]
    if missing:
        raise ValueError(f"Missing required tables: {', '.join(missing)}")


def orders_with_customer_key(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Attach customer_unique_id to orders for leakage-aware feature building."""
    require_tables(tables, ("olist_orders_dataset", "olist_customers_dataset"))
    orders = tables["olist_orders_dataset"].copy()
    customers = tables["olist_customers_dataset"]
    mapping = customers[["customer_id", "customer_unique_id"]].drop_duplicates("customer_id")
    return orders.merge(mapping, on="customer_id", how="left")


def _save_task_result(task: str, result: object, root: Path) -> tuple[dict[str, str], str]:
    if task == "segmentation":
        paths = save_segmentation_artifacts(result, root=root)
    elif task == "churn":
        paths = save_churn_artifacts(result, root=root)
    elif task == "forecasting":
        paths = save_forecast_artifacts(result, root=root)
    else:
        paths = save_sentiment_artifacts(result, root=root)

    interpretation = interpret_artifacts([paths["metrics"]], task_name=task)
    paths["interpretation"] = str(
        save_json(
            asdict(interpretation),
            "interpretation.json",
            subdirectory=task,
            root=root,
        )
    )
    return paths, interpretation.interpretation


def run_task(
    task: str,
    frames: dict[str, pd.DataFrame],
    *,
    approved: bool,
    artifact_root: Path = ARTIFACT_ROOT,
) -> dict[str, object]:
    """Run one explicitly approved Olist task and persist its artifacts."""
    if task not in APPROVED_TASKS:
        raise ValueError(f"Unknown task: {task}")
    if not approved:
        raise PermissionError("Explicit approval is required before running a task.")

    tables = clean_tables(frames)
    result: object

    if task == "segmentation":
        orders = orders_with_customer_key(tables)
        require_tables(tables, ("olist_order_items_dataset",))
        features = build_segmentation_features(
            orders,
            tables["olist_order_items_dataset"],
        )
        result = fit_segmentation(
            features,
            feature_columns=SEGMENTATION_FEATURE_COLUMNS,
            customer_column="customer_unique_id",
        )
        tables_out = {"cluster_summary": result.cluster_summary}
    elif task == "churn":
        require_tables(
            tables,
            ("olist_orders_dataset", "olist_customers_dataset", "olist_order_items_dataset"),
        )
        dataset = build_churn_panel(
            tables["olist_orders_dataset"],
            tables["olist_customers_dataset"],
            items=tables["olist_order_items_dataset"],
        )
        result = train_churn_model(dataset, feature_columns=CHURN_FEATURE_COLUMNS)
        tables_out = {"predictions": result.predictions}
    elif task == "forecasting":
        orders = orders_with_customer_key(tables)
        require_tables(tables, ("olist_order_items_dataset",))
        revenue = build_daily_revenue(orders, tables["olist_order_items_dataset"])
        features = build_forecast_features(revenue)
        result = train_forecast_model(features)
        tables_out = {"predictions": result.predictions}
    else:
        require_tables(tables, ("olist_order_reviews_dataset",))
        result = train_sentiment_model(tables["olist_order_reviews_dataset"])
        tables_out = {"predictions": result.predictions}

    paths, interpretation = _save_task_result(task, result, artifact_root)
    return {
        "metrics": result.metrics,
        "tables": tables_out,
        "artifacts": paths,
        "interpretation": interpretation,
    }
