import pandas as pd

from src.data.cleaner import clean_dataframe


def test_clean_dataframe_normalizes_names_and_drops_null_columns():
    frame = pd.DataFrame({" id ": [1, 2], "empty": [None, None]})

    cleaned, report = clean_dataframe(frame)

    assert list(cleaned.columns) == ["id"]
    assert report.renamed_columns == {" id ": "id"}
    assert report.dropped_all_null_columns == 1


def test_clean_dataframe_drops_duplicate_rows():
    frame = pd.DataFrame({"id": [1, 1, 2], "value": ["a", "a", "b"]})

    cleaned, report = clean_dataframe(frame)

    assert cleaned["id"].tolist() == [1, 2]
    assert report.rows_before == 3
    assert report.rows_after == 2
    assert report.dropped_duplicate_rows == 1


def test_clean_dataframe_respects_disabled_steps():
    frame = pd.DataFrame({" id ": [1, 1], "empty": [None, None]})

    cleaned, report = clean_dataframe(
        frame,
        normalize_column_names=False,
        drop_duplicate_rows=False,
        drop_all_null_columns=False,
    )

    assert list(cleaned.columns) == [" id ", "empty"]
    assert len(cleaned) == 2
    assert report.renamed_columns == {}
    assert report.dropped_all_null_columns == 0
    assert report.dropped_duplicate_rows == 0
