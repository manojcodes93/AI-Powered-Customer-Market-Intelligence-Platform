import pandas as pd

from src.domains.ecommerce.cleaning import (
    add_valid_purchase_flag,
    clean_ecommerce_dataset,
)


def test_clean_orders_preserves_canceled_rows_and_flags_valid_purchase():
    frame = pd.DataFrame(
        {
            "order_id": ["1", "2", "3"],
            "order_purchase_timestamp": ["2024-01-01", "2024-01-02", "bad-date"],
            "order_status": ["delivered", "canceled", "shipped"],
        }
    )

    cleaned, report = clean_ecommerce_dataset("olist_orders_dataset", frame)

    assert cleaned["order_id"].tolist() == ["1", "2"]
    assert cleaned["is_valid_purchase"].tolist() == [True, False]
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_purchase_timestamp"])
    assert report.dropped_invalid_rows == 1
    assert report.domain_actions["valid_purchase_flag"] == "is_valid_purchase"


def test_clean_order_items_coerces_prices_and_drops_invalid_rows():
    frame = pd.DataFrame(
        {
            "order_id": ["1", "2"],
            "product_id": ["p1", "p2"],
            "price": ["10.5", "not-a-number"],
        }
    )

    cleaned, report = clean_ecommerce_dataset("olist_order_items_dataset", frame)

    assert len(cleaned) == 1
    assert cleaned["price"].iloc[0] == 10.5
    assert report.coerced_numeric_columns.get("price") == 1


def test_add_valid_purchase_flag_normalizes_status_text():
    frame = pd.DataFrame(
        {
            "order_status": [" Shipped ", "UNAVAILABLE", None],
        }
    )

    cleaned = add_valid_purchase_flag(frame)

    assert cleaned["is_valid_purchase"].tolist() == [True, False, False]


def test_clean_ecommerce_dataset_unknown_table_uses_generic_cleaner():
    frame = pd.DataFrame({"id": [1, 1], "value": ["a", "a"]})

    cleaned, report = clean_ecommerce_dataset("olist_sellers_dataset", frame)

    assert len(cleaned) == 1
    assert report.dropped_duplicate_rows == 1
    assert report.domain_actions["dataset"] == "olist_sellers_dataset"
