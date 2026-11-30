from datetime import timedelta

import pandas as pd

from src.domains.ecommerce.legacy_application import run_workflow_from_frames


def integration_frames():
    end = pd.Timestamp("2026-01-01")
    snapshots = [
        end - timedelta(days=180),
        end - timedelta(days=270),
        end - timedelta(days=360),
        end - timedelta(days=450),
        end - timedelta(days=540),
    ]
    orders = []
    items = []
    customer_rows = [
        {
            "customer_id": "old_customer",
            "customer_unique_id": "old_customer_unique",
        }
    ]

    orders.append(
        {
            "order_id": "old",
            "customer_id": "old_customer",
            "order_status": "delivered",
            "order_purchase_timestamp": end - timedelta(days=1000),
        }
    )
    items.append({"order_id": "old", "price": 5.0})

    for snapshot_index, snapshot in enumerate(snapshots):
        for index in range(20):
            customer = f"c{snapshot_index}_{index}"
            unique_customer = f"u{snapshot_index}_{index}"
            customer_rows.append(
                {
                    "customer_id": customer,
                    "customer_unique_id": unique_customer,
                }
            )
            order_id = f"obs_{snapshot_index}_{index}"
            orders.append(
                {
                    "order_id": order_id,
                    "customer_id": customer,
                    "order_status": "delivered",
                    "order_purchase_timestamp": snapshot - timedelta(days=10 + index),
                }
            )
            items.append({"order_id": order_id, "price": 10.0 + index})
            if index % 3 == 0:
                prediction_id = f"pred_{snapshot_index}_{index}"
                orders.append(
                    {
                        "order_id": prediction_id,
                        "customer_id": customer,
                        "order_status": "delivered",
                        "order_purchase_timestamp": snapshot + timedelta(days=5),
                    }
                )
                items.append({"order_id": prediction_id, "price": 50.0})

    reviews = pd.DataFrame(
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
    )

    return {
        "olist_customers_dataset.csv": pd.DataFrame(customer_rows),
        "olist_orders_dataset.csv": pd.DataFrame(orders),
        "olist_order_items_dataset.csv": pd.DataFrame(items),
        "olist_order_reviews_dataset.csv": reviews,
    }


def test_end_to_end_workflow_produces_metrics_artifacts_and_grounding(tmp_path):
    result = run_workflow_from_frames(integration_frames(), artifact_root=tmp_path)

    assert set(result.metrics) == {
        "segmentation",
        "churn",
        "forecasting",
        "review_sentiment",
    }
    assert all(task in result.interpretations for task in result.metrics)
    assert all(item.provider_used is False for item in result.interpretations.values())
    assert (tmp_path / "churn" / "metrics.json").exists()
    assert (tmp_path / "review_sentiment" / "predictions.csv").exists()
    assert result.profile.column_count > 0
