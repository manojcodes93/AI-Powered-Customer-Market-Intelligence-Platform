import json

import pandas as pd
import pytest

from src.analysis.dataset_eda import run_eda
from src.analysis.visualizations import (
    plot_categorical_counts,
    plot_datetime_trend,
    plot_numeric_distribution,
)


def test_numeric_and_categorical_summaries_and_correlations():
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, None],
            "score": [2.0, 4.0, 6.0, 8.0],
            "category": ["a", "b", "a", None],
        }
    )

    result = run_eda(frame)

    assert result.numeric_summary.columns.tolist() == [
        "column",
        "count",
        "null_count",
        "mean",
        "std",
        "min",
        "q25",
        "median",
        "q75",
        "max",
        "skew",
    ]
    amount = result.numeric_summary.loc[
        result.numeric_summary["column"] == "amount"
    ].iloc[0]
    assert amount["count"] == 3
    assert amount["null_count"] == 1
    assert amount["mean"] == pytest.approx(2.0)
    assert amount["q25"] == pytest.approx(1.5)
    assert amount["q75"] == pytest.approx(2.5)

    assert result.categorical_summary.columns.tolist() == [
        "column",
        "unique_count",
        "null_count",
        "top_values",
    ]
    category = result.categorical_summary.loc[
        result.categorical_summary["column"] == "category"
    ].iloc[0]
    assert category["unique_count"] == 2
    assert category["null_count"] == 1
    assert "a (2)" in category["top_values"]

    assert result.correlations.loc["amount", "score"] == pytest.approx(1.0)


def test_iqr_outliers_evidence():
    frame = pd.DataFrame({"amount": [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 100.0]})

    result = run_eda(frame)

    assert result.outliers["amount"] == [100.0]
    finding = next(item for item in result.findings if item.id == "outliers:amount")
    assert finding.evidence["count"] == 1
    assert finding.evidence["outlier_count"] == 1
    assert finding.evidence["method"] == "1.5*IQR"
    assert finding.evidence["upper_bound"] == pytest.approx(5.75)


def test_findings_include_strong_correlation_and_no_invented_claims():
    frame = pd.DataFrame(
        {
            "x": list(range(1, 11)),
            "y": [value * 2 for value in range(1, 11)],
            "category": ["a"] * 9 + ["b"],
        }
    )

    result = run_eda(frame)

    correlation_findings = [
        finding
        for finding in result.findings
        if "strong correlation" in finding.statement.lower()
    ]
    assert any(
        finding.id == "correlation:x:y" for finding in correlation_findings
    )
    finding = next(
        item for item in correlation_findings if item.id == "correlation:x:y"
    )
    assert finding.evidence["correlation"] == pytest.approx(1.0)

    statements = " ".join(item.statement.lower() for item in result.findings)
    assert "causes" not in statements
    assert "predicts" not in statements


def test_plotly_json_starts_with_brace_and_contains_data():
    frame = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "category": ["a", "b", "a"],
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "value": [1, 2, 3],
        }
    )

    result = run_eda(frame)

    assert "numeric:x" in result.plots
    assert "categorical:category" in result.plots
    assert "trend:date:value" in result.plots
    for payload in result.plots.values():
        assert payload.startswith("{")
        assert '"data"' in payload
    json.dumps(result.to_dict())


def test_datetime_trend_has_direction_and_first_second_half_means():
    frame = pd.DataFrame(
        {
            "event_date": [f"2024-01-{day:02d}" for day in range(1, 11)],
            "value": list(range(1, 11)),
        }
    )

    result = run_eda(frame)

    trend = result.trends["event_date:value"]
    assert trend["direction"] == "increasing"
    assert trend["first_half_mean"] == pytest.approx(3.0)
    assert trend["second_half_mean"] == pytest.approx(8.0)
    assert trend["absolute_change"] == pytest.approx(5.0)
    assert trend["percent_change"] == pytest.approx(166.6666667, rel=1e-6)


def test_visualizations_raise_key_error_for_missing_columns():
    frame = pd.DataFrame({"x": [1, 2], "date": ["2024-01-01", "2024-01-02"]})

    with pytest.raises(KeyError):
        plot_numeric_distribution(frame, "missing")
    with pytest.raises(KeyError):
        plot_categorical_counts(frame, "missing")
    with pytest.raises(KeyError):
        plot_datetime_trend(frame, "date", "missing")
