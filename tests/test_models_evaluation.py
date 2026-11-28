import pandas as pd
import pytest

from src.models.evaluation import classification_metrics, regression_metrics, time_split


def test_classification_metrics_for_imbalanced_labels():
    metrics = classification_metrics(
        [0, 0, 0, 1],
        [0, 0, 1, 1],
        [0.1, 0.2, 0.6, 0.9],
    )

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["ROC-AUC"] == 1.0
    assert metrics["PR-AUC"] == 1.0


def test_classification_metrics_handle_single_class():
    metrics = classification_metrics([0, 0], [0, 0], [0.1, 0.2])

    assert metrics["ROC-AUC"] is None
    assert metrics["PR-AUC"] is None


def test_regression_metrics_include_mape():
    metrics = regression_metrics([100.0, 200.0], [110.0, 180.0])

    assert metrics["MAE"] == 15.0
    assert metrics["RMSE"] == pytest.approx(15.8113883008)
    assert metrics["MAPE"] == pytest.approx(10.0)


def test_regression_metrics_handle_all_zero_actuals():
    metrics = regression_metrics([0.0, 0.0], [0.0, 0.0])

    assert metrics["MAPE"] == 0.0


def test_time_split_uses_chronological_order():
    frame = pd.DataFrame({"date": [3, 1, 4, 2], "value": [30, 10, 40, 20]})

    train, test = time_split(frame, column="date", train_fraction=0.5)

    assert train["date"].tolist() == [1, 2]
    assert test["date"].tolist() == [3, 4]
