import pandas as pd

from src.core.profiling import profile_dataframe


def test_profile_dataframe_reports_structure_and_nulls():
    frame = pd.DataFrame({"amount": [10, 20, None], "label": ["a", "b", "a"]})

    profile = profile_dataframe(frame, name="sample")

    assert profile.name == "sample"
    assert profile.row_count == 3
    assert profile.column_count == 2
    amount = next(column for column in profile.columns if column.name == "amount")
    assert amount.semantic_type == "numeric"
    assert amount.null_count == 1
    assert amount.null_percentage == 33.33
    assert amount.unique_count == 2


def test_profile_dataframe_detects_date_range():
    frame = pd.DataFrame({"event_date": ["2024-01-01", "2024-01-03", "2024-01-02"]})

    profile = profile_dataframe(frame)
    event_date = profile.columns[0]

    assert event_date.semantic_type == "datetime"
    assert event_date.date_min.startswith("2024-01-01")
    assert event_date.date_max.startswith("2024-01-03")


def test_profile_dataframe_to_dict_is_serializable():
    profile = profile_dataframe(pd.DataFrame({"id": [1, 2]}))

    data = profile.to_dict()

    assert data["row_count"] == 2
    assert data["columns"][0]["name"] == "id"
    assert isinstance(data["created_at"], str)
