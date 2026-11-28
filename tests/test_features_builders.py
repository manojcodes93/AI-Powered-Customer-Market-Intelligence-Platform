import pandas as pd
import pytest

from src.features.builders import (
    aggregate_by,
    calendar_features,
    filter_time_window,
    group_recency_days,
    lag_features,
)


def test_filter_time_window_uses_half_open_interval():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "value": [1, 2, 3],
        }
    )

    result = filter_time_window(
        frame,
        column="date",
        start=pd.Timestamp("2024-01-01"),
        end=pd.Timestamp("2024-01-03"),
    )

    assert result["value"].tolist() == [1, 2]


def test_aggregate_by_flattens_column_names():
    frame = pd.DataFrame({"customer": ["a", "a", "b"], "order": [1, 2, 3], "price": [5, 10, 7]})

    result = aggregate_by(
        frame,
        group_columns=("customer",),
        aggregations={"order": ("nunique",), "price": ("sum", "mean")},
    )

    assert result["order_nunique"].tolist() == [2, 1]
    assert result["price_sum"].tolist() == [15, 7]
    assert "price_mean" in result.columns


def test_group_recency_days_uses_cutoff():
    frame = pd.DataFrame(
        {
            "customer": ["a", "a", "b"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-02"]),
        }
    )

    result = group_recency_days(
        frame,
        group_column="customer",
        timestamp_column="date",
        cutoff=pd.Timestamp("2024-01-05"),
    )

    assert result.loc[result["customer"] == "a", "recency_days"].iloc[0] == 2.0
    assert result.loc[result["customer"] == "b", "recency_days"].iloc[0] == 3.0


def test_lag_features_use_only_past_values():
    result = lag_features(pd.Series([1, 2, 4, 8]), lags=(1, 2), rolling_windows=(2,))

    assert result["lag_1"].iloc[1] == 1
    assert result["lag_2"].iloc[2] == 1
    assert result["rolling_mean_2"].iloc[2] == 1.5
    assert pd.isna(result["lag_1"].iloc[0])


def test_calendar_features_adds_time_fields():
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01 09:30:00"])})

    result = calendar_features(frame["date"])

    assert result["hour"].iloc[0] == 9
    assert result["day_of_week"].iloc[0] == 0
    assert result["month"].iloc[0] == 1
    assert bool(result["is_weekend"].iloc[0]) is False


def test_filter_time_window_requires_column():
    frame = pd.DataFrame({"value": [1]})

    with pytest.raises(KeyError):
        filter_time_window(
            frame,
            column="missing",
            start=pd.Timestamp("2024-01-01"),
            end=pd.Timestamp("2024-01-02"),
        )
