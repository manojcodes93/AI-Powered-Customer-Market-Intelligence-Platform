from src.applications.catalogue import get_application
from src.applications.contracts import (
    ApplicationStatus,
    CompatibilityResult,
    ExecutionResult,
    ExecutionStatus,
)
from src.applications.interpretation import build_application_interpretation
from src.dashboard.presentation import (
    compatibility_options,
    compatibility_sections,
    interpretation_lines,
    result_artifact_names,
)


def test_compatibility_options_include_status_and_implementation_status():
    result = CompatibilityResult(
        application_id="classification",
        status=ApplicationStatus.LIMITED,
        score=0.82,
    )

    options = compatibility_options([result])
    label = next(iter(options))

    assert options[label] == "classification"
    assert "limited" in label.lower()
    assert "82%" in label
    assert get_application("classification").implementation_status in label


def test_compatibility_sections_include_warnings_contract_and_limitations():
    result = CompatibilityResult(
        application_id="classification",
        status=ApplicationStatus.LIMITED,
        score=0.6,
        reasons=["Rows meet the minimum."],
        needs_confirmation=["target column"],
        missing=["binary target"],
        warnings=["Minority class is small."],
    )

    sections = compatibility_sections(result)
    spec = get_application("classification")

    assert {
        "overview",
        "reasons",
        "needs_confirmation",
        "missing",
        "warnings",
        "contract",
        "limitations",
    } == set(sections)
    assert sections["warnings"] == ["Minority class is small."]
    assert sections["limitations"] == list(spec.limitations)
    assert any(line.startswith("Algorithm:") for line in sections["contract"])
    assert any(line.startswith("Baseline:") for line in sections["contract"])
    assert any(line.startswith("Input roles:") for line in sections["contract"])
    assert any(line.startswith("Outputs:") for line in sections["contract"])
    assert any(line.startswith("Implementation:") for line in sections["contract"])


def test_interpretation_lines_include_headline_and_metrics():
    spec = get_application("regression")
    interpretation = build_application_interpretation(
        spec,
        ExecutionStatus.SUCCESS,
        metrics={"mae": 1.25},
        artifacts={},
        messages=[],
    )
    result = ExecutionResult(
        application_id=spec.id,
        status=ExecutionStatus.SUCCESS,
        metrics={"mae": 1.25},
        interpretation=interpretation,
    )

    lines = interpretation_lines(result)

    assert lines[0] == interpretation["headline"]
    assert any(line.startswith("MAE:") for line in lines)
    assert any("1.2500" in line for line in lines)


def test_result_artifact_names_are_sorted_strings():
    result = ExecutionResult(
        application_id="forecasting",
        status=ExecutionStatus.SUCCESS,
        artifacts={"split": {}, "aggregated_periods": [], "baseline_metrics": {}},
    )

    assert result_artifact_names(result) == [
        "aggregated_periods",
        "baseline_metrics",
        "split",
    ]
