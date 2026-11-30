from io import BytesIO

import pandas as pd
import pytest

from src.data.ingestion import load_table


def test_load_table_from_csv_path(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(path, index=False)

    loaded = load_table(path)

    assert loaded.name == "sample.csv"
    assert loaded.suffix == ".csv"
    assert loaded.source_type == "path"
    assert loaded.frame.shape == (2, 2)


def test_load_table_from_upload_like_object():
    payload = BytesIO(b"a,b\n1,x\n2,y\n")
    payload.name = "upload.csv"

    loaded = load_table(payload)

    assert loaded.source_type == "upload"
    assert loaded.frame["a"].tolist() == [1, 2]


def test_load_table_from_xlsx_path(tmp_path):
    path = tmp_path / "sample.xlsx"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(path, index=False, engine="openpyxl")

    loaded = load_table(path)

    assert loaded.suffix == ".xlsx"
    assert loaded.frame.shape == (2, 2)


def test_load_table_rejects_unsupported_suffix(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("a,b\n1,x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_table(path)
