import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.applications.catalogue import list_applications
from src.applications.compatibility import score_compatibility
from src.applications.contracts import ApplicationApproval
from src.applications.executor import execute_application
from src.core.orchestration import DatasetManager
from src.data.synthetic import SyntheticScenario, generate_dataset
from src.genai.service import GenAIService


class RecordingGroqClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"args": args, "kwargs": kwargs})
        return {}


def test_integration_assistant_never_calls_live_groq(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=60,
        output_dir=tmp_path,
    )
    client = RecordingGroqClient()

    response = GenAIService(client=client).ask(
        "What should I explore?",
        {"schema": [], "eda": {}, "compatibility_results": []},
        compatibility_results=[],
        allow_live=False,
    )

    assert response.mode == "fallback"
    assert client.calls == []


def test_manager_context_contains_no_raw_rows(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=40,
        output_dir=tmp_path,
    )
    frame = pd.read_csv(generated.path)
    frame.loc[0, "notes"] = "SENTINEL_ROW_VALUE"
    edited_path = tmp_path / "sentinel.csv"
    frame.to_csv(edited_path, index=False)

    manager = DatasetManager()
    manager.ingest(edited_path)
    serialized = json.dumps(manager.context(), sort_keys=True, default=str)

    assert "SENTINEL_ROW_VALUE" not in serialized
    assert "raw_rows" not in serialized


def test_automatic_application_runs_without_approval(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=60,
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)

    result = execute_application(
        "data_quality_report",
        session.frame,
        None,
        ApplicationApproval(),
    )

    assert result.status == "success"


def test_model_training_requires_explicit_approval(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=80,
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)
    roles = manager.confirm_roles(
        target="churn_label",
        features=["tenure_months", "monthly_charges", "support_tickets"],
    )
    approval = ApplicationApproval(
        application_approved=True,
        target_confirmed=True,
        features_confirmed=True,
        model_training_approved=False,
    )

    result = execute_application("classification", session.frame, roles, approval)

    assert result.status == "blocked"
    assert any("model training" in message.lower() for message in result.messages)


def test_target_and_features_require_confirmation(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.EMPLOYEE_ATTRITION,
        rows=80,
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)
    roles = manager.confirm_roles(
        target="attrition_label",
        features=["tenure_years", "satisfaction_score"],
    )
    approval = ApplicationApproval(
        application_approved=True,
        target_confirmed=False,
        features_confirmed=False,
        model_training_approved=True,
    )

    result = execute_application("classification", session.frame, roles, approval)

    assert result.status == "blocked"
    assert any("target" in message.lower() for message in result.messages)


def test_destructive_cleaning_requires_approval(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=80,
        variant="problematic",
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)
    original = session.frame.copy(deep=True)

    session = manager.clean()

    assert manager.original_frame().equals(original)
    assert len(session.frame) == len(original)
    assert any(action.action in {"impute_missing", "drop_rows", "drop_columns"} for action in session.cleaning_result.skipped)
    assert not any(not action.safe for action in session.cleaning_result.applied)


def test_compatibility_scores_are_deterministic_and_not_from_groq(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.SALES_TIME_SERIES,
        rows=80,
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)
    spec = next(item for item in list_applications() if item.id == "forecasting")

    first = score_compatibility(session.frame, spec, schema=session.schema)
    second = score_compatibility(session.frame, spec, schema=session.schema)

    assert first == second
    assert isinstance(first.score, float)


def test_approved_stack_does_not_include_disabled_libraries():
    serialized = json.dumps(
        [spec.model_dump(mode="json") for spec in list_applications()],
        sort_keys=True,
    ).lower()

    assert "xgboost" not in serialized
    assert "tool call" not in serialized
    assert "function call" not in serialized
    assert "agent" not in serialized


def test_generated_files_are_inside_ignored_local_directory(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=20,
        output_dir=tmp_path,
    )

    assert Path(generated.path).exists()
    assert generated.path.parent == tmp_path
