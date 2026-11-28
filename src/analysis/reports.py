import json
from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from src.analysis.eda import EdaSummary, build_eda_summary


@dataclass
class ReportFigure:
    """Named Plotly figure for a report."""

    name: str
    figure: go.Figure


@dataclass
class EdaReport:
    """Reusable EDA report with summary tables and figures."""

    name: str
    summary: EdaSummary
    figures: list[ReportFigure]

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation of the report."""
        return {
            "name": self.name,
            "row_count": self.summary.row_count,
            "column_count": self.summary.column_count,
            "tables": {
                "numeric": self.summary.numeric.to_dict(orient="records"),
                "categorical": self.summary.categorical.to_dict(orient="records"),
                "datetime": self.summary.datetime.to_dict(orient="records"),
                "text": self.summary.text.to_dict(orient="records"),
                "missing": self.summary.missing.to_dict(orient="records"),
            },
            "figures": [
                {"name": item.name, "figure": json.loads(item.figure.to_json())}
                for item in self.figures
            ],
        }


def plot_missingness(summary: EdaSummary) -> ReportFigure:
    """Plot null percentage for every column."""
    figure = go.Figure(
        data=[go.Bar(x=summary.missing["column"], y=summary.missing["null_percentage"])]
    )
    figure.update_layout(
        title="Missing values by column",
        xaxis_title="Column",
        yaxis_title="Null percentage",
    )
    return ReportFigure(name="missingness", figure=figure)


def plot_numeric_histograms(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[ReportFigure]:
    """Plot one histogram per numeric column."""
    figures: list[ReportFigure] = []
    for column in columns:
        figure = go.Figure(data=[go.Histogram(x=frame[column].dropna())])
        figure.update_layout(title=f"Distribution of {column}")
        figures.append(ReportFigure(name=f"numeric_{column}", figure=figure))
    return figures


def plot_categorical_counts(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    top_n: int = 10,
) -> list[ReportFigure]:
    """Plot value counts for categorical columns."""
    figures: list[ReportFigure] = []
    for column in columns:
        counts = frame[column].dropna().astype(str).value_counts().head(top_n)
        figure = go.Figure(data=[go.Bar(x=counts.index.tolist(), y=counts.values.tolist())])
        figure.update_layout(title=f"Top values in {column}")
        figures.append(ReportFigure(name=f"categorical_{column}", figure=figure))
    return figures


def plot_datetime_counts(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    frequency: str = "D",
) -> list[ReportFigure]:
    """Plot record counts over time for datetime-like columns."""
    figures: list[ReportFigure] = []
    for column in columns:
        non_null = frame[column].dropna()
        parsed = (
            pd.to_datetime(non_null, errors="coerce", format="mixed")
            if not non_null.empty
            else pd.Series(dtype="datetime64[ns]")
        )
        counts = parsed.dt.to_period(frequency).astype(str).value_counts().sort_index()
        figure = go.Figure(data=[go.Bar(x=counts.index.tolist(), y=counts.values.tolist())])
        figure.update_layout(title=f"Records over time for {column}")
        figures.append(ReportFigure(name=f"datetime_{column}", figure=figure))
    return figures


def plot_text_lengths(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[ReportFigure]:
    """Plot character-length distributions for text columns."""
    figures: list[ReportFigure] = []
    for column in columns:
        lengths = frame[column].dropna().astype(str).str.len()
        figure = go.Figure(data=[go.Histogram(x=lengths.tolist())])
        figure.update_layout(title=f"Text length in {column}")
        figures.append(ReportFigure(name=f"text_{column}", figure=figure))
    return figures


def build_eda_report(
    frame: pd.DataFrame,
    *,
    name: str = "dataset",
    date_threshold: float = 0.9,
    top_n: int = 5,
    time_frequency: str = "D",
) -> EdaReport:
    """Build a generic EDA report with all summaries and figures."""
    summary = build_eda_summary(
        frame,
        name=name,
        date_threshold=date_threshold,
        top_n=top_n,
    )
    figures: list[ReportFigure] = [plot_missingness(summary)]
    figures.extend(plot_numeric_histograms(frame, summary.columns_by_type["numeric"]))
    figures.extend(
        plot_categorical_counts(frame, summary.columns_by_type["categorical"], top_n=top_n)
    )
    figures.extend(
        plot_datetime_counts(frame, summary.columns_by_type["datetime"], frequency=time_frequency)
    )
    figures.extend(plot_text_lengths(frame, summary.columns_by_type["text"]))
    return EdaReport(name=name, summary=summary, figures=figures)
