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


def test_clean_dataframe_trims_text_and_converts_blanks_to_null():
    frame = pd.DataFrame({"id": [1, 2, 3], "name": ["  Alpha  ", "   ", "Beta"]})

    cleaned, report = clean_dataframe(frame)

    assert cleaned["name"].iloc[0] == "Alpha"
    assert pd.isna(cleaned["name"].iloc[1])
    assert report.trimmed_cells == 2
    assert report.blank_to_null_cells == 1


def test_clean_dataframe_coerces_numeric_values():
    frame = pd.DataFrame({"id": [1, 2, 3], "value": ["1", "bad", None]})

    cleaned, report = clean_dataframe(frame, numeric_columns=("value",))

    assert cleaned["value"].iloc[0] == 1.0
    assert pd.isna(cleaned["value"].iloc[1])
    assert report.coerced_numeric_columns == {"value": 1}


def test_clean_dataframe_parses_dates_and_counts_invalid_values():
    frame = pd.DataFrame({"id": [1, 2, 3], "event_date": ["2024-01-01", "not-a-date", None]})

    cleaned, report = clean_dataframe(frame, date_columns=("event_date",))

    assert pd.api.types.is_datetime64_any_dtype(cleaned["event_date"])
    assert pd.isna(cleaned["event_date"].iloc[1])
    assert report.parsed_date_columns == {"event_date": 1}


def test_clean_dataframe_drops_empty_rows():
    frame = pd.DataFrame({"a": [None, 1], "b": [None, 2]})

    cleaned, report = clean_dataframe(frame)

    assert len(cleaned) == 1
    assert report.dropped_empty_rows == 1


def test_clean_dataframe_drops_rows_missing_required_values():
    frame = pd.DataFrame({"id": [1, None], "value": ["a", "b"]})

    cleaned, report = clean_dataframe(frame, required_columns=("id",))

    assert cleaned["id"].tolist() == [1]
    assert report.dropped_invalid_rows == 1
