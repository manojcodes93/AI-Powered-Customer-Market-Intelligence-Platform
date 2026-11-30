import pandas as pd
import pytest

from src.dashboard.workflow import (
    MAX_PREVIEW_ROWS,
    build_approved_spec,
    clean_uploaded_tables,
    format_task_label,
    preview_table,
    profile_uploaded_tables,
    recommend_tasks,
    run_selected_task,
    scalar_metrics,
)


def upload_frames():
    return {
        "olist_customers_dataset.csv": pd.DataFrame(
            {"customer_id": ["c1", "c2"], "customer_unique_id": ["u1", "u2"]}
        ),
        "olist_orders_dataset.csv": pd.DataFrame(
            {
                "order_id": ["o1", "o2"],
                "customer_id": ["c1", "c2"],
                "order_status": ["delivered", "canceled"],
                "order_purchase_timestamp": ["2024-01-01", "2024-01-02"],
            }
        ),
        "olist_order_items_dataset.csv": pd.DataFrame(
            {"order_id": ["o1", "o2"], "price": [10.0, 20.0]}
        ),
        "olist_order_reviews_dataset.csv": pd.DataFrame(
            {
                "review_id": [f"r{index}" for index in range(12)],
                "review_score": [5, 5, 4, 5, 4, 5, 1, 2, 1, 2, 1, 2],
                "review_comment_message": [
                    "produto excelente",
                    "muito bom",
                    "chegou rapido e bom",
                    "otima qualidade",
                    "estou satisfeito",
                    "produto perfeito",
                    "produto ruim",
                    "entrega atrasada",
                    "chegou quebrado",
                    "pessima qualidade",
                    "nao recomendo",
                    "valor alto",
                ],
            }
        ),
    }


def test_profile_and_recommend_tasks_from_uploaded_frames():
    profile = profile_uploaded_tables(upload_frames())

    names = {column.name for column in profile.columns}
    assert "order_id" in names
    assert "review_score" in names

    candidates = recommend_tasks(profile)
    candidate_names = [candidate.name for candidate in candidates]

    assert "churn" in candidate_names
    assert "review_sentiment" in candidate_names


def test_build_approved_spec_is_executable_shape():
    profile = profile_uploaded_tables(upload_frames())
    candidate = recommend_tasks(profile)[0]

    spec = build_approved_spec(candidate)

    assert spec.approved is True
    assert spec.task == candidate.name
    assert spec.steps == ("profile", "eda_report", "clean")


def test_clean_uploaded_tables_adds_valid_purchase_flag():
    cleaned = clean_uploaded_tables(upload_frames())

    assert "is_valid_purchase" in cleaned["olist_orders_dataset"].columns


def test_run_selected_task_review_sentiment(tmp_path):
    result = run_selected_task(
        "review_sentiment",
        upload_frames(),
        approved=True,
        artifact_root=tmp_path,
    )

    assert "F1" in result["metrics"]
    assert "predictions" in result["tables"]
    assert "interpretation" in result
    assert (tmp_path / "review_sentiment" / "metrics.json").exists()


def test_preview_table_caps_dashboard_rows():
    table = pd.DataFrame({"value": range(MAX_PREVIEW_ROWS + 5)})

    preview = preview_table(table)

    assert len(preview) == MAX_PREVIEW_ROWS


def test_format_task_label_for_dashboard_display():
    assert format_task_label("review_sentiment") == "Review Sentiment"


def test_scalar_metrics_flattens_nested_values():
    metrics = {"F1": 0.9, "model": {"MAE": 12.5}, "features": ["a", "b"]}

    values = scalar_metrics(metrics)

    assert values == {"F1": 0.9, "model.MAE": 12.5}


def test_run_selected_task_requires_explicit_approval():
    with pytest.raises(PermissionError, match="Explicit approval"):
        run_selected_task("review_sentiment", upload_frames())


def test_run_selected_task_rejects_unknown_task():
    with pytest.raises(ValueError, match="Unknown task"):
        run_selected_task("unknown", upload_frames(), approved=True)
