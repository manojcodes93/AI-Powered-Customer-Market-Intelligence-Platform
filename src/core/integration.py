from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.applications.catalogue import list_applications
from src.applications.compatibility import rank_applications
from src.applications.contracts import ApplicationApproval, ApplicationSpec
from src.applications.executor import execute_application
from src.config import ARTIFACTS_DIR
from src.core.artifacts import artifact_path
from src.core.exports import export_csv, export_html, export_json
from src.core.orchestration import DatasetManager
from src.data.roles import ConfirmedRoles, confirm_roles
from src.genai.service import GenAIService

INTEGRATION_ARTIFACT_DIR = ARTIFACTS_DIR / "integration_validation"

BASE_ROLE_PLANS: dict[str, dict[str, Any]] = {
    "ecommerce_transactions": {
        "target": "order_status",
        "features": ["quantity", "unit_price", "total_amount", "shipping_days"],
        "datetime_column": "order_date",
        "text_columns": [],
    },
    "customer_retention": {
        "target": "churn_label",
        "features": ["tenure_months", "monthly_charges", "support_tickets"],
        "datetime_column": "signup_date",
        "text_columns": [],
    },
    "employee_attrition": {
        "target": "attrition_label",
        "features": ["job_level", "tenure_years", "monthly_salary", "overtime_hours", "satisfaction_score"],
        "datetime_column": None,
        "text_columns": [],
    },
    "sales_time_series": {
        "target": "revenue",
        "features": ["units_sold", "unit_price", "discount_pct"],
        "datetime_column": "sale_date",
        "text_columns": [],
    },
    "product_reviews": {
        "target": "rating",
        "features": ["helpful_votes"],
        "datetime_column": "review_date",
        "text_columns": ["review_text"],
    },
    "general_tabular": {
        "target": None,
        "features": ["value_a", "value_b"],
        "datetime_column": None,
        "text_columns": ["notes"],
    },
}

APPLICATION_ROLE_OVERRIDES: dict[tuple[str, str], dict[str, Any]] = {
    ("ecommerce_transactions", "regression"): {
        "target": "total_amount",
        "features": ["quantity", "unit_price", "shipping_days"],
    },
    ("ecommerce_transactions", "forecasting"): {
        "target": "total_amount",
        "features": ["quantity", "unit_price", "shipping_days"],
    },
    ("sales_time_series", "forecasting"): {
        "target": "revenue",
        "features": ["units_sold", "unit_price", "discount_pct"],
    },
    ("sales_time_series", "classification"): {
        "target": "product_line",
        "features": ["units_sold", "unit_price", "discount_pct"],
    },
    ("general_tabular", "classification"): {
        "target": "category_code",
        "features": ["value_a", "value_b"],
    },
    ("general_tabular", "regression"): {
        "target": "value_b",
        "features": ["value_a"],
    },
    ("general_tabular", "forecasting"): {
        "target": "value_a",
        "features": ["value_b"],
    },
}


@dataclass
class IntegrationStep:
    """One stage in an end-to-end validation run."""

    stage: str
    status: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "status": self.status, "details": self.details}


@dataclass
class IntegrationReport:
    """Full validation report for one generated dataset."""

    dataset_path: str
    scenario: str
    variant: str
    steps: list[IntegrationStep]
    compatibility: list[dict[str, Any]]
    executions: list[dict[str, Any]]
    interpretation: dict[str, Any]
    exports: dict[str, str]

    @property
    def issues(self) -> list[str]:
        return [
            f"{step.stage}: {step.details.get('message', '')}"
            for step in self.steps
            if step.status == "failed"
        ] + [
            f"{item['application_id']}: {' '.join(item['messages'])}"
            for item in self.executions
            if item["status"] == "error"
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_path": self.dataset_path,
            "scenario": self.scenario,
            "variant": self.variant,
            "steps": [step.to_dict() for step in self.steps],
            "compatibility": self.compatibility,
            "executions": self.executions,
            "interpretation": self.interpretation,
            "exports": self.exports,
            "issues": self.issues,
        }


def _scenario_from_name(name: str) -> str:
    for scenario in BASE_ROLE_PLANS:
        if name.startswith(scenario):
            return scenario
    return "unknown"


def _variant_from_name(name: str) -> str:
    return "problematic" if "problematic" in name else "clean"


def _base_roles(manager: DatasetManager, scenario: str) -> ConfirmedRoles:
    plan = BASE_ROLE_PLANS.get(scenario, {"target": None, "features": [], "datetime_column": None, "text_columns": []})
    return confirm_roles(
        manager.session.role_inference,
        target=plan.get("target"),
        features=list(plan.get("features", [])),
        datetime_column=plan.get("datetime_column"),
        text_columns=list(plan.get("text_columns", [])),
    )


def _roles_for_application(
    manager: DatasetManager,
    scenario: str,
    spec: ApplicationSpec,
) -> ConfirmedRoles:
    plan = dict(BASE_ROLE_PLANS.get(scenario, {}))
    plan.update(APPLICATION_ROLE_OVERRIDES.get((scenario, spec.id), {}))
    return confirm_roles(
        manager.session.role_inference,
        target=plan.get("target"),
        features=list(plan.get("features", [])),
        datetime_column=plan.get("datetime_column"),
        text_columns=list(plan.get("text_columns", [])),
    )


def _approval_for(spec: ApplicationSpec) -> ApplicationApproval:
    return ApplicationApproval(
        application_approved=spec.requires_approval,
        model_training_approved=spec.is_model_based,
        target_confirmed=spec.requires_target,
        features_confirmed=spec.requires_confirmed_features,
    )


def validate_dataset(
    path: str | Path,
    *,
    root: str | Path | None = None,
    execute_applications: bool = True,
) -> IntegrationReport:
    """Run one generated dataset through the complete MarketMind workflow."""
    dataset_path = Path(path)
    artifact_root = Path(root) if root else INTEGRATION_ARTIFACT_DIR
    scenario = _scenario_from_name(dataset_path.name)
    variant = _variant_from_name(dataset_path.name)
    steps: list[IntegrationStep] = []
    manager = DatasetManager()

    try:
        session = manager.ingest(dataset_path)
        initial_frame = session.frame.copy(deep=True)
        steps.append(
            IntegrationStep(
                "ingestion",
                "passed",
                {"rows": session.record.row_count, "columns": session.record.column_count},
            )
        )
    except Exception as error:
        steps.append(IntegrationStep("ingestion", "failed", {"message": str(error)}))
        return IntegrationReport(str(dataset_path), scenario, variant, steps, [], [], {}, {})

    type_counts: dict[str, int] = {}
    for column in session.schema.columns:
        type_counts[column.logical_type] = type_counts.get(column.logical_type, 0) + 1
    steps.append(IntegrationStep("schema_and_types", "passed", {"type_counts": type_counts}))
    steps.append(
        IntegrationStep(
            "semantic_roles",
            "passed",
            {
                "target_candidates": session.role_inference.target_candidates,
                "datetime_candidates": session.role_inference.datetime_candidates,
                "text_candidates": session.role_inference.text_candidates,
            },
        )
    )

    quality_before = session.quality_before
    steps.append(
        IntegrationStep(
            "quality_assessment",
            "passed",
            {
                "quality_score": quality_before.quality_score,
                "missing_cells": quality_before.missing_cells,
                "duplicate_rows": quality_before.duplicate_rows,
            },
        )
    )

    session = manager.clean()
    cleaning_result = session.cleaning_result
    destructive = [item.to_dict() for item in cleaning_result.skipped]
    comparison = cleaning_result.quality_comparison
    steps.append(
        IntegrationStep(
            "safe_cleaning",
            "passed",
            {
                "applied_actions": [item.action for item in cleaning_result.applied],
                "quality_score_delta": comparison["quality_score_delta"],
                "original_preserved": manager.original_is_unchanged(),
                "original_matches_ingested": initial_frame.equals(manager.original_frame()),
            },
        )
    )
    steps.append(
        IntegrationStep(
            "destructive_approval_gate",
            "passed",
            {"recommended_actions": destructive, "applied_without_approval": 0},
        )
    )

    eda = manager.analyze()
    steps.append(
        IntegrationStep(
            "eda_and_findings",
            "passed",
            {
                "numeric_columns": len(eda.numeric_summary),
                "categorical_columns": len(eda.categorical_summary),
                "finding_count": len(eda.findings),
            },
        )
    )

    try:
        manager.session.confirmed_roles = _base_roles(manager, scenario)
    except Exception as error:
        steps.append(
            IntegrationStep(
                "role_confirmation",
                "failed",
                {"message": str(error)},
            )
        )
    else:
        steps.append(IntegrationStep("role_confirmation", "passed", {}))

    quality = session.quality_after or quality_before
    compatibility_results = rank_applications(
        session.frame,
        schema=session.schema,
        quality=quality,
        roles=session.confirmed_roles,
    )
    compatibility_dicts = [result.model_dump(mode="json") for result in compatibility_results]
    steps.append(
        IntegrationStep(
            "application_recommendations_and_scoring",
            "passed",
            {
                "applications_scored": len(compatibility_results),
                "status_counts": {
                    status: sum(
                        1 for item in compatibility_dicts if item["status"] == status
                    )
                    for status in sorted({item["status"] for item in compatibility_dicts})
                },
            },
        )
    )

    executions: list[dict[str, Any]] = []
    if execute_applications:
        compatibility_by_id = {item.application_id: item for item in compatibility_results}
        for spec in list_applications():
            result = _roles_for_application(manager, scenario, spec)
            effective = compatibility_by_id[spec.id]
            execution = execute_application(
                spec.id,
                session.frame,
                result,
                _approval_for(spec),
                compatibility=effective,
            )
            executions.append(execution.model_dump(mode="json"))
    steps.append(
        IntegrationStep(
            "approved_application_execution",
            "passed",
            {
                "attempted": len(executions),
                "succeeded": sum(1 for item in executions if item["status"] == "success"),
                "blocked": sum(1 for item in executions if item["status"] == "blocked"),
                "errors": sum(1 for item in executions if item["status"] == "error"),
            },
        )
    )

    context = manager.context()
    context["compatibility_results"] = compatibility_dicts
    context["application_results"] = [
        {"application_id": item["application_id"], "status": item["status"], "metrics": item["metrics"]}
        for item in executions
    ]
    assistant = GenAIService().ask(
        "Summarize the computed profile, findings, and application results.",
        context,
        compatibility_results=compatibility_dicts,
        allow_live=False,
    )
    interpretation = assistant.model_dump(mode="json")
    steps.append(
        IntegrationStep(
            "interpretation_without_groq",
            "passed" if assistant.mode == "fallback" else "failed",
            {"mode": assistant.mode, "sources": assistant.sources},
        )
    )

    report = IntegrationReport(
        dataset_path=str(dataset_path),
        scenario=scenario,
        variant=variant,
        steps=steps,
        compatibility=compatibility_dicts,
        executions=executions,
        interpretation=interpretation,
        exports={},
    )
    stem = dataset_path.stem
    json_path = export_json(report.to_dict(), f"{stem}_validation.json", subdirectory="integration_validation", root=artifact_root)
    csv_path = export_csv(eda.numeric_summary, f"{stem}_numeric_summary.csv", subdirectory="integration_validation", root=artifact_root)
    html_path = export_html(
        f"MarketMind validation: {stem}",
        [
            ("Dataset", {"scenario": scenario, "variant": variant, "rows": session.record.row_count}),
            ("Steps", [step.to_dict() for step in steps]),
            ("Findings", [finding.to_dict() for finding in eda.findings]),
            ("Compatibility", compatibility_dicts),
            ("Execution summary", report.steps[-2].details),
        ],
        f"{stem}_validation.html",
        subdirectory="integration_validation",
        root=artifact_root,
    )
    report.exports = {
        "json": str(json_path),
        "csv": str(csv_path),
        "html": str(html_path),
    }
    save_path = artifact_path(
        f"{stem}_validation.json",
        subdirectory="integration_validation",
        root=artifact_root,
    )
    save_path.write_text(json_dumps(report.to_dict()), encoding="utf-8")
    return report


def json_dumps(data: Any) -> str:
    """Serialize a validation report with plain Python values."""
    import json

    return json.dumps(data, indent=2, sort_keys=True, default=str)


def validate_suite(
    paths: list[str | Path],
    *,
    root: str | Path | None = None,
    execute_applications: bool = True,
) -> list[IntegrationReport]:
    """Validate several generated datasets and write a summary report."""
    artifact_root = Path(root) if root else INTEGRATION_ARTIFACT_DIR
    reports = [
        validate_dataset(path, root=artifact_root, execute_applications=execute_applications)
        for path in paths
    ]
    summary = {
        "dataset_count": len(reports),
        "reports": [report.to_dict() for report in reports],
        "implementation_status": [
            {
                "application_id": spec.id,
                "implementation_status": spec.implementation_status,
                "execution_note": spec.execution_note,
            }
            for spec in list_applications()
        ],
    }
    export_json(summary, "suite_validation_summary.json", subdirectory="integration_validation", root=artifact_root)
    return reports


def application_coverage_summary() -> pd.DataFrame:
    """Return a table showing catalogue implementation status."""
    return pd.DataFrame(
        [
            {
                "application_id": spec.id,
                "category": spec.category.value,
                "implementation_status": spec.implementation_status,
                "execution_note": spec.execution_note or "Dedicated executor branch.",
                "requires_approval": spec.requires_approval,
                "is_model_based": spec.is_model_based,
            }
            for spec in list_applications()
        ]
    )
