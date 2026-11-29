from inspect import signature

import pandas as pd
import pytest

from src.domains.ecommerce.adapter import PREDICTION_DAYS
from src.domains.ecommerce.features import (
    build_churn_dataset,
    build_churn_panel,
    build_daily_revenue,
    build_forecast_features,
    build_segmentation_features,
)


def test_build_segmentation_features_uses_only_valid_orders():
    orders = pd.DataFrame(
        {
            "customer_unique_id": ["u1", "u1", "u1"],
            "order_id": ["o1", "o2", "o3"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2024-01-01", "2024-01-03", "2024-01-05"]
            ),
            "order_status": ["delivered", "shipped", "canceled"],
        }
    )
    items = pd.DataFrame({"order_id": ["o1", "o2", "o3"], "price": [10.0, 20.0, 100.0]})

    result = build_segmentation_features(
        orders,
        items,
        cutoff=pd.Timestamp("2024-01-04"),
    )

    row = result.iloc[0]
    assert row["frequency_orders"] == 2
    assert row["monetary_value"] == 30.0
    assert row["average_order_value"] == 15.0
    assert row["recency_days"] == 1.0


def test_build_segmentation_features_uses_order_value_not_item_price_mean():
    orders = pd.DataFrame(
        {
            "customer_unique_id": ["u1"],
            "order_id": ["o1"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01"]),
            "order_status": ["delivered"],
        }
    )
    items = pd.DataFrame({"order_id": ["o1", "o1"], "price": [10.0, 20.0]})

    result = build_segmentation_features(orders, items)

    row = result.iloc[0]
    assert row["frequency_orders"] == 1
    assert row["monetary_value"] == 30.0
    assert row["average_order_value"] == 30.0


def test_build_churn_dataset_uses_180_day_windows_excluding_canceled_activity():
    snapshot = pd.Timestamp("2024-01-01") + pd.Timedelta(days=180)
    dataset_end = snapshot + pd.Timedelta(days=180)
    orders = pd.DataFrame(
        {
            "customer_id": ["c1", "c1", "c2", "c2", "c3"],
            "order_id": ["obs1", "pred1", "obs2", "pred2", "end"],
            "order_purchase_timestamp": [
                snapshot - pd.Timedelta(days=10),
                snapshot + pd.Timedelta(days=5),
                snapshot - pd.Timedelta(days=20),
                snapshot + pd.Timedelta(days=10),
                dataset_end,
            ],
            "order_status": ["delivered", "delivered", "shipped", "canceled", "delivered"],
        }
    )
    customers = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3"],
            "customer_unique_id": ["u1", "u2", "u3"],
        }
    )
    items = pd.DataFrame(
        {
            "order_id": ["obs1", "pred1", "obs2", "pred2", "end"],
            "price": [10.0, 500.0, 20.0, 700.0, 1.0],
        }
    )

    result = build_churn_dataset(orders, customers, items=items)
    result = result.set_index("customer_unique_id")

    assert result.loc["u1", "churn_label"] == 0
    assert result.loc["u2", "churn_label"] == 1
    assert result.loc["u1", "monetary_value"] == 10.0
    assert result.loc["u2", "monetary_value"] == 20.0
    assert result["snapshot_date"].iloc[0] == snapshot
    assert result["prediction_window_end"].iloc[0] == dataset_end


def test_build_churn_panel_default_spacing_matches_prediction_window():
    parameter = signature(build_churn_panel).parameters["spacing_days"]

    assert parameter.default == PREDICTION_DAYS


def test_build_churn_dataset_rejects_window_changes():
    orders = pd.DataFrame(
        {
            "customer_id": ["c1"],
            "order_id": ["o1"],
            "order_purchase_timestamp": [pd.Timestamp("2024-01-01")],
            "order_status": ["delivered"],
        }
    )
    customers = pd.DataFrame(
        {"customer_id": ["c1"], "customer_unique_id": ["u1"]}
    )

    with pytest.raises(ValueError, match="180 days"):
        build_churn_dataset(orders, customers, observation_days=90)


def test_build_daily_revenue_fills_missing_dates():
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "order_purchase_timestamp": pd.to_datetime(["2024-01-01", "2024-01-03"]),
            "order_status": ["delivered", "delivered"],
        }
    )
    items = pd.DataFrame({"order_id": ["o1", "o2"], "price": [10.0, 5.0]})

    result = build_daily_revenue(orders, items)

    assert result["date"].tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]
    assert result["revenue"].tolist() == [10.0, 0.0, 5.0]


def test_build_forecast_features_never_uses_current_value():
    revenue = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "revenue": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
        }
    )

    result = build_forecast_features(revenue, lags=(1,), rolling_windows=(2,))

    assert result["lag_1"].iloc[0] == 1.0
    assert result["rolling_mean_2"].iloc[1] == 1.5
    assert len(result) == 7
