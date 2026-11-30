import numpy as np
import pandas as pd
import pytest

from src.applications import executor as executor_module
from src.applications.catalogue import get_application
from src.applications.compatibility import score_compatibility
from src.applications.contracts import (
    ApplicationApproval,
    ApplicationStatus,
    CompatibilityResult,
    ExecutionStatus,
)
from src.applications.executor import execute_application
from src.data.roles import confirm_roles, infer_roles


def _approved() -> ApplicationApproval:
    return ApplicationApproval(
        application_approved=True,
        target_confirmed=True,
        features_confirmed=True,
        model_training_approved=True,
    )


def _classification_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": list(range(40)),
            "churn_label": ["no", "yes"] * 20,
        }
    )


def _classification_roles(frame: pd.DataFrame):
    return confirm_roles(
        infer_roles(frame),
        target="churn_label",
        features=["amount"],
        text_columns=[],
    )


def _automatic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [f"2024-01-{index + 1:02d}" for index in range(20)],
            "amount": list(range(20)),
            "score": [index * 3 for index in range(20)],
            "plan": ["free", "paid"] * 10,
            "review_text": ["a long customer review with several words"] * 20,
        }
    )


def _assert_aggregate_only(value):
    if isinstance(value, (pd.DataFrame, pd.Series)):
        raise AssertionError("Raw tabular objects are not allowed in artifacts")
    if isinstance(value, dict):
        for key, item in value.items():
            assert str(key).lower() not in {"rows", "raw_rows", "data"}
            _assert_aggregate_only(item)
    elif isinstance(value, (list, tuple, np.ndarray)):
        for item in value:
            _assert_aggregate_only(item)


def test_blocked_without_application_and_model_training_approval(monkeypatch):
    frame = _classification_frame()
    roles = _classification_roles(frame)

    def forbidden(*args, **kwargs):
        raise AssertionError("Model training must not start on a blocked run")

    monkeypatch.setattr(executor_module, "LogisticRegression", forbidden)

    missing_all = execute_application(
        "classification", frame, roles, ApplicationApproval()
    )
    assert missing_all.status is ExecutionStatus.BLOCKED

    missing_training = execute_application(
        "classification",
        frame,
        roles,
        ApplicationApproval(
            application_approved=True,
            target_confirmed=True,
            features_confirmed=True,
        ),
    )
    assert missing_training.status is ExecutionStatus.BLOCKED
    assert any("model training" in message for message in missing_training.messages)


def test_supervised_target_and_feature_confirmations_are_enforced(monkeypatch):
    frame = _classification_frame()
    roles = _classification_roles(frame)
    forced = CompatibilityResult(
        application_id="classification",
        status=ApplicationStatus.READY,
        score=1.0,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Model training must not start on a blocked run")

    monkeypatch.setattr(executor_module, "LogisticRegression", forbidden)

    target_not_confirmed = execute_application(
        "classification",
        frame,
        roles,
        ApplicationApproval(
            application_approved=True,
            features_confirmed=True,
            model_training_approved=True,
        ),
        compatibility=forced,
    )
    assert target_not_confirmed.status is ExecutionStatus.BLOCKED

    roles_not_confirmed = execute_application(
        "classification",
        frame,
        None,
        _approved(),
        compatibility=forced,
    )
    assert roles_not_confirmed.status is ExecutionStatus.BLOCKED


def test_automatic_applications_return_aggregate_artifacts_only():
    frame = _automatic_frame()
    automatic_ids = [
        spec.id
        for spec in [get_application(app_id) for app_id in [
            "data_quality_report",
            "statistical_summary",
            "correlation_analysis",
            "univariate_eda",
            "bivariate_eda",
            "trend_analysis",
            "outlier_detection",
        ]]
        if spec.category.value == "automatic"
    ]

    for application_id in automatic_ids:
        result = execute_application(application_id, frame, None, ApplicationApproval())
        assert result.status is ExecutionStatus.SUCCESS
        assert result.metrics
        _assert_aggregate_only(result.artifacts)


def test_classification_adds_binary_metrics_and_expected_artifacts():
    frame = _classification_frame()
    roles = _classification_roles(frame)
    spec = get_application("classification")
    assert score_compatibility(frame, spec, roles=roles).status is ApplicationStatus.READY

    result = execute_application("classification", frame, roles, _approved())

    assert result.status is ExecutionStatus.SUCCESS
    assert {"accuracy", "precision_weighted", "recall_weighted", "f1_weighted"} <= set(
        result.metrics
    )
    assert "pr_auc" in result.metrics
    assert "majority_class_baseline" in result.metrics
    assert len(result.artifacts["classes"]) == 2
    matrix = result.artifacts["confusion_matrix"]
    assert len(matrix) == 2 and all(len(row) == 2 for row in matrix)
    splits = result.artifacts["split_counts"]
    assert splits["train_rows"] + splits["test_rows"] == splits["total_rows"]


def test_unknown_application_raises_and_runtime_errors_return_error(monkeypatch):
    frame = _classification_frame()
    roles = _classification_roles(frame)

    with pytest.raises(KeyError):
        execute_application("missing_application", frame, roles, _approved())

    single_class = pd.DataFrame(
        {"amount": list(range(20)), "churn_label": ["yes"] * 20}
    )
    forced = CompatibilityResult(
        application_id="classification",
        status=ApplicationStatus.READY,
        score=1.0,
    )
    blocked = execute_application(
        "classification", single_class, roles, _approved(), compatibility=forced
    )
    assert blocked.status is ExecutionStatus.BLOCKED
    assert blocked.messages

    def fail(*args, **kwargs):
        raise RuntimeError("controlled failure")

    monkeypatch.setattr(executor_module, "_run_classification", fail)
    errored = execute_application("classification", frame, roles, _approved())
    assert errored.status is ExecutionStatus.ERROR
    assert any("controlled failure" in message for message in errored.messages)


def test_regression_segmentation_and_anomaly_execute_with_approved_roles():
    frame = pd.DataFrame(
        {
            "x": list(range(30)),
            "noise": [index % 4 for index in range(30)],
            "segment_a": [float(index % 5) for index in range(30)],
            "target": [3 * index + (index % 4) for index in range(30)],
        }
    )
    roles = confirm_roles(
        infer_roles(frame),
        target="target",
        features=["x", "noise", "segment_a"],
        text_columns=[],
    )

    regression = execute_application("regression", frame, roles, _approved())
    assert regression.status is ExecutionStatus.SUCCESS
    assert {"mae", "rmse", "r2", "mean_baseline_mae"} <= set(regression.metrics)

    segmentation = execute_application(
        "segmentation", frame, roles, _approved(), params={"n_clusters": 3}
    )
    assert segmentation.status is ExecutionStatus.SUCCESS
    assert "inertia" in segmentation.metrics
    assert segmentation.artifacts["cluster_sizes"]

    anomaly = execute_application(
        "anomaly_detection", frame, roles, _approved(), params={"contamination": 0.1}
    )
    assert anomaly.status is ExecutionStatus.SUCCESS
    assert {"anomaly_count", "anomaly_rate"} <= set(anomaly.metrics)
    assert isinstance(anomaly.artifacts["flagged_positions"], list)
