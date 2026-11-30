import pandas as pd

from src.data.roles import confirm_roles, infer_roles
from src.data.schema import infer_schema, normalize_column_name


def test_normalize_column_name_handles_spaces_and_symbols():
    assert normalize_column_name("  Total Amount ($) ") == "total_amount"


def test_infer_schema_identifies_logical_types():
    frame = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "amount": [10, 20, 30, 40],
            "plan": ["free", "paid", "paid", "free"],
            "review_text": [
                "This is a detailed customer review",
                "Another long customer review here",
                "The product arrived on time",
                "Support answered all questions",
            ],
            "churn_label": ["no", "yes", "no", "yes"],
        }
    )

    schema = infer_schema(frame)

    types = {column.name: column.logical_type for column in schema.columns}
    assert types["order_date"] == "datetime"
    assert types["amount"] == "numeric"
    assert types["plan"] == "categorical"
    assert types["review_text"] == "text"


def test_infer_roles_suggests_target_datetime_and_text():
    frame = pd.DataFrame(
        {
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "amount": [10, 20, 30],
            "review_text": ["very detailed review text here", "another long review text", "final detailed review text"],
            "churn_label": ["no", "yes", "no"],
        }
    )

    roles = infer_roles(frame)

    assert "churn_label" in roles.target_candidates
    assert "order_date" in roles.datetime_candidates
    assert "review_text" in roles.text_candidates
    assert "amount" in roles.feature_candidates


def test_confirm_roles_removes_target_from_features():
    frame = pd.DataFrame({"amount": [1, 2, 3], "churn_label": ["no", "yes", "no"]})
    inference = infer_roles(frame)

    confirmed = confirm_roles(
        inference,
        target="churn_label",
        features=["amount", "churn_label"],
    )

    assert confirmed.target == "churn_label"
    assert confirmed.features == ("amount",)
    assert confirmed.assignments["churn_label"] == "target"
