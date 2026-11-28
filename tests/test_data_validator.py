import pandas as pd
import pytest

from src.data.validator import validate_csv, validate_dataframe


def test_validate_dataframe_accepts_valid_frame():
    frame = pd.DataFrame({"id": [1, 2], "value": [10, 20]})

    result = validate_dataframe(frame, required_columns=["id", "value"])

    assert result.is_valid
    assert result.errors == []


def test_validate_dataframe_reports_missing_columns():
    frame = pd.DataFrame({"id": [1]})

    result = validate_dataframe(frame, required_columns=["id", "amount"])

    assert not result.is_valid
    assert "Missing required columns: amount." in result.errors


def test_validate_dataframe_reports_empty_frame():
    result = validate_dataframe(pd.DataFrame())

    assert not result.is_valid
    assert "DataFrame has no rows." in result.errors
    assert "DataFrame has no columns." in result.errors


def test_validate_dataframe_reports_duplicate_columns():
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])

    result = validate_dataframe(frame)

    assert not result.is_valid
    assert "Duplicate column names: a." in result.errors


def test_validate_dataframe_warns_about_all_null_columns():
    frame = pd.DataFrame({"id": [1], "empty": [None]})

    result = validate_dataframe(frame)

    assert result.is_valid
    assert "All-null columns: empty." in result.warnings


def test_validate_csv_uses_file_stem_as_name(tmp_path):
    path = tmp_path / "raw_table.csv"
    pd.DataFrame({"id": [1, 2]}).to_csv(path, index=False)

    result = validate_csv(path, min_rows=2)

    assert result.name == "raw_table"
    assert result.is_valid


def test_validate_csv_rejects_too_few_rows(tmp_path):
    path = tmp_path / "small.csv"
    pd.DataFrame({"id": [1]}).to_csv(path, index=False)

    result = validate_csv(path, min_rows=3)

    assert not result.is_valid
    assert any("at least 3 rows" in error for error in result.errors)
