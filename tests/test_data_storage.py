import pandas as pd
import pytest

from src.data.storage import list_tables, load_dataframe, save_dataframe


def test_save_and_load_dataframe_round_trip(tmp_path):
    db_path = tmp_path / "nested" / "warehouse.db"
    frame = pd.DataFrame({"id": [1, 2], "value": ["a", "b"]})

    save_dataframe(frame, "sample_table", db_path)
    loaded = load_dataframe("sample_table", db_path)

    assert loaded.shape == frame.shape
    assert loaded["id"].tolist() == [1, 2]
    assert db_path.exists()


def test_list_tables_returns_user_tables(tmp_path):
    db_path = tmp_path / "warehouse.db"
    frame = pd.DataFrame({"id": [1]})

    save_dataframe(frame, "alpha", db_path)
    save_dataframe(frame, "beta", db_path)

    assert list_tables(db_path) == ["alpha", "beta"]


def test_save_dataframe_append_mode(tmp_path):
    db_path = tmp_path / "warehouse.db"
    frame = pd.DataFrame({"id": [1, 2]})

    save_dataframe(frame, "events", db_path)
    save_dataframe(frame, "events", db_path, if_exists="append")

    assert len(load_dataframe("events", db_path)) == 4


def test_save_dataframe_rejects_invalid_table_name(tmp_path):
    frame = pd.DataFrame({"id": [1]})

    with pytest.raises(ValueError):
        save_dataframe(frame, "bad-table", tmp_path / "warehouse.db")


def test_save_dataframe_rejects_invalid_if_exists(tmp_path):
    frame = pd.DataFrame({"id": [1]})

    with pytest.raises(ValueError):
        save_dataframe(frame, "events", tmp_path / "warehouse.db", if_exists="delete")
