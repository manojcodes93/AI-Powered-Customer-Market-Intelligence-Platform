import pandas as pd

from src.applications.compatibility import score_compatibility
from src.applications.contracts import (
    ApplicationApproval,
    ApplicationCategory,
    ApplicationStatus,
    ExecutionStatus,
)
from src.applications.executor import execute_application
from src.applications.catalogue import get_application
from src.data.roles import confirm_roles, infer_roles


def _frame() -> pd.DataFrame:
    texts = []
    labels = []
    for index in range(40):
        if index % 2 == 0:
            texts.append(f"review {index} great product with fast shipping")
            labels.append("positive")
        else:
            texts.append(f"review {index} poor quality and slow delivery")
            labels.append("negative")
    return pd.DataFrame({"review_text": texts, "label": labels})


def _approved() -> ApplicationApproval:
    return ApplicationApproval(
        application_approved=True,
        target_confirmed=True,
        features_confirmed=True,
        model_training_approved=True,
    )


def _roles(frame: pd.DataFrame, *, with_target: bool = True, with_text: bool = True):
    return confirm_roles(
        infer_roles(frame),
        target="label" if with_target else None,
        features=["review_text"],
        text_columns=["review_text"] if with_text else [],
    )


def test_text_apps_require_text_columns_and_labels():
    frame = _frame()
    no_text_roles = _roles(frame, with_text=False)
    no_text = score_compatibility(
        frame, get_application("sentiment_analysis"), roles=no_text_roles
    )
    assert no_text.status is ApplicationStatus.NEEDS_INFORMATION
    assert "text columns" in no_text.needs_confirmation

    no_label_roles = _roles(frame, with_target=False)
    no_label = score_compatibility(
        frame, get_application("sentiment_analysis"), roles=no_label_roles
    )
    assert no_label.status is ApplicationStatus.NEEDS_INFORMATION
    assert "target column" in no_label.needs_confirmation

    blocked = execute_application(
        "sentiment_analysis", frame, no_label_roles, _approved()
    )
    assert blocked.status is ExecutionStatus.BLOCKED


def test_sentiment_and_text_classification_report_owner_confirmed_labels():
    frame = _frame()
    roles = _roles(frame)

    for application_id in ("sentiment_analysis", "text_classification"):
        spec = get_application(application_id)
        assert spec.category is ApplicationCategory.TEXT
        assert spec.min_text_columns == 1
        assert (
            score_compatibility(frame, spec, roles=roles).status
            is ApplicationStatus.READY
        )
        result = execute_application(application_id, frame, roles, _approved())
        assert result.status is ExecutionStatus.SUCCESS
        assert {
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "majority_class_baseline",
        } <= set(result.metrics)
        assert len(result.artifacts["classes"]) == 2
        report = result.artifacts["label_confirmation_report"].lower()
        assert "owner-confirmed" in report
        assert any("owner-confirmed" in message for message in result.messages)


def test_text_theme_discovery_message_says_exploratory():
    frame = _frame()
    roles = _roles(frame, with_target=False)

    result = execute_application("text_theme_discovery", frame, roles, _approved())

    assert result.status is ExecutionStatus.SUCCESS
    assert "exploratory" in " ".join(result.messages).lower()
    assert "top_terms_per_cluster" in result.artifacts
    assert result.artifacts["cluster_sizes"]
    assert result.metrics["cluster_count"] == len(result.artifacts["cluster_sizes"])
