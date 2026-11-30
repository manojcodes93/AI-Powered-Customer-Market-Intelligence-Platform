import pandas as pd

from src.applications.catalogue import get_application
from src.applications.compatibility import score_compatibility
from src.applications.contracts import (
    ApplicationApproval,
    ApplicationStatus,
    ExecutionStatus,
)
from src.applications.executor import execute_application
from src.data.roles import confirm_roles, infer_roles


def _frame(valid_dates: bool = True) -> pd.DataFrame:
    dates = (
        [
            timestamp.strftime("%Y-%m-%d")
            for timestamp in pd.date_range("2024-01-01", periods=40)
        ]
        if valid_dates
        else ["not-a-date"] * 40
    )
    return pd.DataFrame(
        {
            "date": dates,
            "demand": [index + (index % 3) for index in range(40)],
            "promo": [0, 1] * 20,
        }
    )


def _roles(frame: pd.DataFrame, datetime_column: str = "date"):
    return confirm_roles(
        infer_roles(frame),
        target="demand",
        features=["promo"],
        datetime_column=datetime_column,
        text_columns=[],
    )


def _approved() -> ApplicationApproval:
    return ApplicationApproval(
        application_approved=True,
        target_confirmed=True,
        features_confirmed=True,
        model_training_approved=True,
    )


def test_forecasting_uses_chronological_split_with_train_time_before_test_time():
    frame = _frame()
    roles = _roles(frame)
    spec = get_application("forecasting")
    assert score_compatibility(frame, spec, roles=roles).status is ApplicationStatus.READY

    result = execute_application(
        "forecasting", frame, roles, _approved(), params={"period": "D"}
    )

    assert result.status is ExecutionStatus.SUCCESS
    assert {"mae", "rmse", "mape", "naive_last_value_mae"} <= set(result.metrics)
    split = result.artifacts["split_details"]
    assert split["method"] == "chronological"
    assert pd.Timestamp(split["train_max_time"]) < pd.Timestamp(split["test_min_time"])
    assert split["train_max_time_before_test_min_time"] is True
    assert split["train_rows"] + split["test_rows"] == split["aggregated_periods"]


def test_forecasting_rejects_unparseable_datetime_without_training(monkeypatch):
    from src.applications import executor as executor_module

    frame = _frame(valid_dates=False)
    roles = _roles(frame, datetime_column="date")

    def forbidden(*args, **kwargs):
        raise AssertionError("Forecast model must not train on a blocked run")

    monkeypatch.setattr(executor_module, "LinearRegression", forbidden)

    result = execute_application("forecasting", frame, roles, _approved())
    assert result.status is ExecutionStatus.BLOCKED


def test_forecasting_supports_freq_alias_and_monthly_aggregation():
    frame = _frame()
    roles = _roles(frame)

    result = execute_application(
        "forecasting", frame, roles, _approved(), params={"freq": "M"}
    )

    assert result.status is ExecutionStatus.SUCCESS
    assert result.artifacts["period"] == "M"
    split = result.artifacts["split"]
    assert pd.Timestamp(split["train_max_time"]) < pd.Timestamp(split["test_min_time"])
