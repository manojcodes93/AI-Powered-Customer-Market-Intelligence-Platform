import pandas as pd

from src.data.cleaning import apply_cleaning_plan, build_cleaning_plan
from src.data.quality import assess_quality, compare_quality
from src.data.schema import infer_schema


def _frame():
    return pd.DataFrame(
        {
            " Customer Name ": [" Alice ", "Bob", "Carol", ""],
            "amount": ["10", "20", "30", "40"],
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "empty_col": [None, None, None, None],
            "group": ["a", "a", "b", None],
        }
    )


def test_safe_cleaning_applies_only_safe_actions():
    frame = _frame()
    schema = infer_schema(frame)
    quality = assess_quality(frame, schema)
    plan = build_cleaning_plan(frame, schema, quality)
    actions = {item.action for item in plan}

    result = apply_cleaning_plan(frame, plan)

    assert {"normalize_column_names", "trim_strings", "blank_strings_to_null"} <= actions
    assert {item.action for item in result.skipped} <= {"impute_missing", "drop_columns", "drop_duplicate_rows"}
    assert "customer_name" in result.frame.columns
    assert result.frame["customer_name"].iloc[0] == "Alice"
    assert pd.isna(result.frame["customer_name"].iloc[3])
    assert pd.api.types.is_numeric_dtype(result.frame["amount"])
    assert "empty_col" not in result.frame.columns
    assert "dropped_duplicate_rows" not in result.changes


def test_destructive_cleaning_requires_explicit_approval():
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    plan = build_cleaning_plan(frame)

    skipped = apply_cleaning_plan(frame, plan)
    approved = apply_cleaning_plan(frame, plan, approved_actions={"drop_duplicate_rows"})

    assert skipped.frame.shape == (3, 2)
    assert approved.frame.shape == (2, 2)
    assert approved.changes["dropped_duplicate_rows"] == 1


def test_quality_comparison_reports_before_and_after_values():
    frame = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", "z"]})
    before = assess_quality(frame)
    after = assess_quality(frame.dropna())

    comparison = compare_quality(before, after)

    assert comparison["rows_before"] == 3
    assert comparison["rows_after"] == 2
    assert comparison["missing_cells_after"] == 0
    assert "quality_score_delta" in comparison
