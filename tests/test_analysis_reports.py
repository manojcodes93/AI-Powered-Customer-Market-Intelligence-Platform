import pandas as pd

from src.analysis.reports import build_eda_report, plot_missingness


def mixed_frame():
    return pd.DataFrame(
        {
            "amount": list(range(20)),
            "category": ["a"] * 20,
            "event_date": [f"2024-01-{day:02d}" for day in range(1, 21)],
            "comment": [f"text {index}" for index in range(20)],
        }
    )


def test_build_eda_report_creates_figures_for_each_column_type():
    report = build_eda_report(mixed_frame(), name="sample")

    names = [item.name for item in report.figures]
    assert names == [
        "missingness",
        "numeric_amount",
        "categorical_category",
        "datetime_event_date",
        "text_comment",
    ]


def test_build_eda_report_to_dict_is_serializable():
    report = build_eda_report(mixed_frame(), name="sample")

    data = report.to_dict()

    assert data["name"] == "sample"
    assert data["row_count"] == 20
    assert "numeric" in data["tables"]
    assert data["figures"][0]["name"] == "missingness"
    assert "data" in data["figures"][0]["figure"]


def test_plot_missingness_uses_null_percentages():
    frame = pd.DataFrame({"id": [1, 2], "value": [1, None]})
    report = build_eda_report(frame, name="sample")
    missing_figure = report.figures[0].figure

    assert list(missing_figure.data[0].x) == ["id", "value"]
    assert list(missing_figure.data[0].y) == [0.0, 50.0]


def test_plot_missingness_accepts_summary_directly():
    report = build_eda_report(mixed_frame(), name="sample")

    figure = plot_missingness(report.summary)

    assert figure.name == "missingness"
