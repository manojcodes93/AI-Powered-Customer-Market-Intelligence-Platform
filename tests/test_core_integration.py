import json
from pathlib import Path

import pytest

from src.applications.catalogue import list_applications
from src.core.integration import (
    application_coverage_summary,
    validate_dataset,
    validate_suite,
)
from src.data.synthetic import SyntheticScenario, generate_dataset


def test_validate_dataset_runs_all_workflow_stages(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=80,
        output_dir=tmp_path,
    )

    report = validate_dataset(generated.path, root=tmp_path / "artifacts")

    assert report.issues == []
    assert {step.stage for step in report.steps} == {
        "ingestion",
        "schema_and_types",
        "semantic_roles",
        "quality_assessment",
        "safe_cleaning",
        "destructive_approval_gate",
        "eda_and_findings",
        "role_confirmation",
        "application_recommendations_and_scoring",
        "approved_application_execution",
        "interpretation_without_groq",
    }
    assert all(step.status == "passed" for step in report.steps)
    assert len(report.compatibility) == len(list_applications())
    assert len(report.executions) == len(list_applications())


def test_validate_dataset_preserves_original_and_blocks_destructive_changes(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.ECOMMERCE_TRANSACTIONS,
        rows=80,
        variant="problematic",
        output_dir=tmp_path,
    )

    report = validate_dataset(generated.path, root=tmp_path / "artifacts")

    cleaning = next(step for step in report.steps if step.stage == "safe_cleaning")
    approval_gate = next(
        step for step in report.steps if step.stage == "destructive_approval_gate"
    )
    assert cleaning.details["original_preserved"] is True
    assert cleaning.details["original_matches_ingested"] is True
    assert approval_gate.details["applied_without_approval"] == 0
    assert approval_gate.details["recommended_actions"]


def test_validate_dataset_uses_deterministic_fallback_and_writes_exports(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.PRODUCT_REVIEWS,
        rows=80,
        output_dir=tmp_path,
    )

    report = validate_dataset(generated.path, root=tmp_path / "artifacts")

    assert report.interpretation["mode"] == "fallback"
    assert len(report.exports) == 3
    for export_path in report.exports.values():
        assert Path(export_path).exists()
    saved_report = Path(report.exports["json"])
    assert json.loads(saved_report.read_text(encoding="utf-8"))["scenario"] == report.scenario


def test_validate_suite_writes_summary_and_covers_all_applications(tmp_path):
    clean = generate_dataset(
        SyntheticScenario.SALES_TIME_SERIES,
        rows=60,
        output_dir=tmp_path,
    )
    problematic = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=60,
        variant="problematic",
        output_dir=tmp_path,
    )

    reports = validate_suite([clean.path, problematic.path], root=tmp_path / "artifacts")

    assert len(reports) == 2
    assert all(report.issues == [] for report in reports)
    summary_path = tmp_path / "artifacts" / "integration_validation" / "suite_validation_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["dataset_count"] == 2
    assert {item["application_id"] for item in summary["implementation_status"]} == {
        spec.id for spec in list_applications()
    }


def test_application_coverage_summary_marks_every_app_implemented():
    coverage = application_coverage_summary()

    assert len(coverage) == len(list_applications())
    assert set(coverage["implementation_status"]) == {"implemented"}


@pytest.mark.parametrize(
    "scenario",
    [
        SyntheticScenario.CUSTOMER_RETENTION,
        SyntheticScenario.SALES_TIME_SERIES,
        SyntheticScenario.PRODUCT_REVIEWS,
    ],
)
def test_representative_scenarios_execute_without_errors(tmp_path, scenario):
    generated = generate_dataset(scenario, rows=60, variant="problematic", output_dir=tmp_path)

    report = validate_dataset(generated.path, root=tmp_path / "artifacts")

    assert not [item for item in report.executions if item["status"] == "error"]
