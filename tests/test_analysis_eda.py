import pandas as pd

from src.analysis.eda import (
    build_eda_summary,
    summarize_categorical,
    summarize_datetime,
    summarize_missing,
    summarize_numeric,
    summarize_text,
)


def test_summarize_numeric_reports_statistics():
    frame = pd.DataFrame({"amount": [10, 20, None]})

    summary = summarize_numeric(frame, ("amount",))

    assert summary.iloc[0]["column"] == "amount"
    assert summary.iloc[0]["count"] == 2
    assert summary.iloc[0]["null_count"] == 1
    assert summary.iloc[0]["mean"] == 15.0
    assert summary.iloc[0]["min"] == 10.0
    assert summary.iloc[0]["max"] == 20.0


def test_summarize_categorical_reports_top_values():
    frame = pd.DataFrame({"category": ["a", "b", "a", None]})

    summary = summarize_categorical(frame, ("category",), top_n=2)

    assert summary.iloc[0]["unique_count"] == 2
    assert summary.iloc[0]["null_count"] == 1
    assert "a (2)" in summary.iloc[0]["top_values"]


def test_summarize_datetime_reports_range():
    frame = pd.DataFrame({"event_date": ["2024-01-01", "2024-01-03", "2024-01-02"]})

    summary = summarize_datetime(frame, ("event_date",))

    assert summary.iloc[0]["min"].startswith("2024-01-01")
    assert summary.iloc[0]["max"].startswith("2024-01-03")


def test_summarize_text_reports_lengths():
    frame = pd.DataFrame({"comment": ["short", "much longer text", None]})

    summary = summarize_text(frame, ("comment",))

    assert summary.iloc[0]["non_empty_count"] == 2
    assert summary.iloc[0]["null_count"] == 1
    assert summary.iloc[0]["max_characters"] == 16


def test_summarize_missing_reports_percentages():
    frame = pd.DataFrame({"id": [1, 2], "value": [1, None]})

    summary = summarize_missing(frame)

    assert summary.loc[summary["column"] == "value", "null_percentage"].iloc[0] == 50.0


def test_build_eda_summary_groups_columns_by_type():
    frame = pd.DataFrame(
        {
            "amount": list(range(20)),
            "category": ["a"] * 20,
            "event_date": [f"2024-01-{day:02d}" for day in range(1, 21)],
            "comment": [f"text {index}" for index in range(20)],
        }
    )

    summary = build_eda_summary(frame, name="sample", top_n=3)

    assert summary.name == "sample"
    assert summary.columns_by_type["numeric"] == ("amount",)
    assert summary.columns_by_type["categorical"] == ("category",)
    assert summary.columns_by_type["datetime"] == ("event_date",)
    assert summary.columns_by_type["text"] == ("comment",)
