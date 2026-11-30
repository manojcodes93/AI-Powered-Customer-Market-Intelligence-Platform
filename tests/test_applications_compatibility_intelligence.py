import pandas as pd

from src.applications import executor as executor_module
from src.applications.catalogue import get_application
from src.applications.compatibility import (
    compatibility_fingerprint,
    refresh_compatibility,
    score_compatibility,
)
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
    return pd.DataFrame({"amount": list(range(20)), "label": ["no", "yes"] * 10})


def _classification_roles(frame: pd.DataFrame, target: str = "label"):
    return confirm_roles(
        infer_roles(frame),
        target=target,
        features=["amount"],
        text_columns=[],
    )


def test_fingerprint_changes_when_frame_shape_or_confirmed_roles_change():
    frame = pd.DataFrame({"amount": [1, 2, 3], "label": ["no", "yes", "no"]})
    spec = get_application("classification")

    base = compatibility_fingerprint(frame, spec)
    changed_shape = compatibility_fingerprint(
        pd.concat([frame, frame.iloc[[0]]], ignore_index=True), spec
    )
    changed_roles = compatibility_fingerprint(
        frame, spec, _classification_roles(frame)
    )

    assert len({base, changed_shape, changed_roles}) == 3


def test_refresh_compatibility_recomputes_stale_supplied_result():
    frame = _classification_frame()
    roles = _classification_roles(frame)
    spec = get_application("classification")
    fresh = score_compatibility(frame, spec, roles=roles)
    stale = CompatibilityResult(
        application_id=spec.id,
        status=ApplicationStatus.READY,
        score=1.0,
        reasons=["Caller supplied READY."],
        fingerprint="stale-fingerprint",
    )

    refreshed = refresh_compatibility(stale, frame, spec, roles=roles)

    assert refreshed.fingerprint == fresh.fingerprint
    assert refreshed.status == fresh.status
    assert refreshed.score == fresh.score
    assert refreshed.reasons[0].startswith("Stored compatibility was stale")
    assert any("recomputed from the current dataset" in reason for reason in refreshed.reasons)
    assert refresh_compatibility(fresh, frame, spec, roles=roles) == fresh


def test_forged_ready_result_with_matching_fingerprint_cannot_bypass_hard_gate(
    monkeypatch,
):
    frame = pd.DataFrame({"amount": [1, 2, 3], "label": ["no", "yes", "no"]})
    roles = _classification_roles(frame)
    spec = get_application("classification")
    forged = CompatibilityResult(
        application_id=spec.id,
        status=ApplicationStatus.READY,
        score=1.0,
        reasons=["Forged READY."],
        fingerprint=compatibility_fingerprint(frame, spec, roles),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Model training must not start after a hard gate failure")

    monkeypatch.setattr(executor_module, "LogisticRegression", forbidden)
    result = execute_application(
        "classification", frame, roles, _approved(), compatibility=forged
    )

    assert result.status is ExecutionStatus.BLOCKED
    assert any("unsupported" in message.lower() for message in result.messages)


def test_class_imbalance_warning_is_reported_for_binary_target():
    frame = pd.DataFrame(
        {"amount": list(range(40)), "label": ["no"] * 38 + ["yes"] * 2}
    )
    roles = _classification_roles(frame)

    result = score_compatibility(frame, get_application("classification"), roles=roles)

    assert result.status is ApplicationStatus.LIMITED
    assert any(
        "minority class" in warning.lower() and "PR-AUC" in warning
        for warning in result.warnings
    )
    assert any("fewer than 10 rows" in warning.lower() for warning in result.warnings)


def test_duplicate_text_warning_is_reported():
    texts = [f"long distinct customer review number {index} with useful words" for index in range(10)]
    texts[1] = texts[0]
    texts[3] = texts[2]
    frame = pd.DataFrame({"review_text": texts})
    roles = confirm_roles(
        infer_roles(frame),
        target=None,
        features=[],
        text_columns=["review_text"],
    )

    result = score_compatibility(
        frame, get_application("text_theme_discovery"), roles=roles
    )

    assert any("Repeated text entries may leak" in warning for warning in result.warnings)


def test_stale_ready_result_cannot_bypass_hard_gate_during_execution(monkeypatch):
    frame = pd.DataFrame({"amount": [1, 2, 3], "label": ["no", "yes", "no"]})
    roles = _classification_roles(frame)
    stale = CompatibilityResult(
        application_id="classification",
        status=ApplicationStatus.READY,
        score=1.0,
        reasons=["Caller supplied READY."],
        fingerprint="stale-fingerprint",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Model training must not start after a hard gate failure")

    monkeypatch.setattr(executor_module, "LogisticRegression", forbidden)

    result = execute_application(
        "classification", frame, roles, _approved(), compatibility=stale
    )

    assert result.status is ExecutionStatus.BLOCKED
    assert any("unsupported" in message.lower() for message in result.messages)
    assert any("does not allow execution" in message for message in result.messages)
