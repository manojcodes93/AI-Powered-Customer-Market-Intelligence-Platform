import pandas as pd

from src.data.cleaner import CleaningReport, clean_dataframe
from src.domains.ecommerce.adapter import EXCLUDED_ORDER_STATUSES

ORDER_DATE_COLUMNS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)
ORDER_ITEM_NUMERIC_COLUMNS = ("price", "freight_value")
PAYMENT_NUMERIC_COLUMNS = ("payment_value",)
REVIEW_DATE_COLUMNS = ("review_creation_date", "review_answer_timestamp")
VALID_PURCHASE_COLUMN = "is_valid_purchase"


def clean_orders(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean Olist orders without discarding canceled or unavailable rows."""
    return clean_dataframe(
        frame,
        date_columns=ORDER_DATE_COLUMNS,
        required_columns=("order_id", "order_purchase_timestamp"),
    )


def clean_order_items(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean Olist order items with numeric coercion."""
    return clean_dataframe(
        frame,
        numeric_columns=ORDER_ITEM_NUMERIC_COLUMNS,
        required_columns=("order_id", "product_id", "price"),
    )


def clean_order_payments(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean Olist payments with numeric coercion."""
    return clean_dataframe(
        frame,
        numeric_columns=PAYMENT_NUMERIC_COLUMNS,
        required_columns=("order_id",),
    )


def clean_order_reviews(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean Olist reviews and review timestamps."""
    return clean_dataframe(
        frame,
        date_columns=REVIEW_DATE_COLUMNS,
        required_columns=("review_id",),
    )


def add_valid_purchase_flag(
    frame: pd.DataFrame,
    *,
    status_column: str = "order_status",
    flag_column: str = VALID_PURCHASE_COLUMN,
) -> pd.DataFrame:
    """Flag valid purchases using the approved inactivity-churn rule."""
    cleaned = frame.copy()
    statuses = cleaned[status_column].astype("string").str.strip().str.lower()
    excluded = {status.lower() for status in EXCLUDED_ORDER_STATUSES}
    cleaned[flag_column] = statuses.notna() & ~statuses.isin(excluded)
    return cleaned


def clean_ecommerce_dataset(
    name: str,
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the correct Olist cleaning rules for one named table."""
    cleaners = {
        "olist_orders_dataset": clean_orders,
        "olist_order_items_dataset": clean_order_items,
        "olist_order_payments_dataset": clean_order_payments,
        "olist_order_reviews_dataset": clean_order_reviews,
    }
    cleaner = cleaners.get(name, clean_dataframe)
    cleaned, report = cleaner(frame)

    if name == "olist_orders_dataset":
        cleaned = add_valid_purchase_flag(cleaned)
        report.domain_actions["valid_purchase_flag"] = VALID_PURCHASE_COLUMN

    report.domain_actions["dataset"] = name
    return cleaned, report
