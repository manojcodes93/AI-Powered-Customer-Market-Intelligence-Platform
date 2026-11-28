import pandas as pd
import pytest

from src.data.loader import list_csv_files, load_csv, load_csv_directory


def test_load_csv_reads_file(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(path, index=False)

    frame = load_csv(path)

    assert frame.shape == (2, 2)
    assert frame["a"].tolist() == [1, 2]


def test_list_csv_files_sorted_and_csv_only(tmp_path):
    (tmp_path / "b.csv").write_text("a\n1\n", encoding="utf-8")
    (tmp_path / "a.csv").write_text("a\n1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")

    assert [path.name for path in list_csv_files(tmp_path)] == ["a.csv", "b.csv"]


def test_load_csv_directory_uses_file_stems(tmp_path):
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "first.csv", index=False)
    pd.DataFrame({"b": [2]}).to_csv(tmp_path / "second.csv", index=False)

    frames = load_csv_directory(tmp_path)

    assert sorted(frames) == ["first", "second"]
    assert frames["second"]["b"].tolist() == [2]


def test_load_csv_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_list_csv_files_missing_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        list_csv_files(tmp_path / "missing")
