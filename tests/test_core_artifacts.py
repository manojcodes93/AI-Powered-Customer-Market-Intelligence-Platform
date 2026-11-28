import pandas as pd

from src.core.artifacts import load_json, save_dataframe, save_json


def test_save_and_load_json(tmp_path):
    path = save_json({"accuracy": 0.9}, "metrics.json", subdirectory="churn", root=tmp_path)

    assert path.exists()
    assert load_json(path) == {"accuracy": 0.9}


def test_save_dataframe_creates_csv(tmp_path):
    frame = pd.DataFrame({"cluster": [0, 1], "count": [3, 5]})

    path = save_dataframe(frame, "clusters.csv", subdirectory="segmentation", root=tmp_path)

    assert path.exists()
    assert pd.read_csv(path)["count"].tolist() == [3, 5]
