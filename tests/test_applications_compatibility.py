import inspect

import pandas as pd

from src.applications import compatibility as compatibility_module
from src.applications.catalogue import get_application
from src.applications.compatibility import rank_applications, score_compatibility
from src.data.roles import confirm_roles, infer_roles


def _classification_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": list(range(20)),
            "churn_label": ["no", "yes"] * 10,
        }
    )


def _forecasting_frame(valid_dates: bool = True) -> pd.DataFrame:
    dates = (
        [f"2024-01-{index + 1:02d}" for index in range(30)]
        if valid_dates
        else ["not-a-date"] * 30
    )
    return pd.DataFrame(
        {
            "date": dates,
            "demand": list(range(30)),
            "promo": [0, 1] * 15,
        }
    )


def test_compatibility_scores_are_deterministic_and_not_generated_by_groq():
    frame = _classification_frame()
    spec = get_application("classification")

    first = score_compatibility(frame, spec)
    second = score_compatibility(frame, spec)

    assert first == second
    assert first.application_id == "classification"
    assert isinstance(first.score, float)
    assert "groq" not in inspect.getsource(compatibility_module).lower()


def test_hard_gate_failure_is_unsupported_with_low_score():
    frame = pd.DataFrame({"amount": [1, 2, 3], "churn_label": ["no", "yes", "no"]})
    result = score_compatibility(frame, get_application("classification"))

    assert result.status.value == "unsupported"
    assert result.score <= 0.2
    assert any("rows" in item for item in result.missing)


def test_missing_confirmations_are_needs_information_not_unsupported():
    frame = _classification_frame()
    result = score_compatibility(frame, get_application("classification"))

    assert result.status.value == "needs_information"
    assert result.score <= 0.6
    assert "target column" in result.needs_confirmation
    assert "feature columns" in result.needs_confirmation
    assert result.missing == []


def test_confirmed_roles_make_compatible_supervised_app_ready():
    frame = _classification_frame()
    roles = confirm_roles(
        infer_roles(frame),
        target="churn_label",
        features=["amount"],
        text_columns=[],
    )
    result = score_compatibility(
        frame, get_application("classification"), roles=roles
    )

    assert result.status.value == "ready"
    assert result.score >= 0.75
    assert result.needs_confirmation == []


def test_binary_target_gate_uses_exactly_two_non_null_values():
    frame = pd.DataFrame(
        {
            "amount": list(range(20)),
            "churn_label": ["a", "b", "c"] * 6 + ["a", "b"],
        }
    )
    roles = confirm_roles(
        infer_roles(frame),
        target="churn_label",
        features=["amount"],
        text_columns=[],
    )
    result = score_compatibility(frame, get_application("churn_analysis"), roles=roles)

    assert result.status.value == "unsupported"
    assert result.score <= 0.2
    assert any("binary" in item for item in result.missing)


def test_datetime_gate_requires_real_parseable_column_and_confirmation():
    bad_frame = _forecasting_frame(valid_dates=False)
    bad_roles = confirm_roles(
        infer_roles(bad_frame),
        target="demand",
        features=["promo"],
        datetime_column="date",
        text_columns=[],
    )
    bad_result = score_compatibility(
        bad_frame, get_application("forecasting"), roles=bad_roles
    )
    assert bad_result.status.value == "unsupported"
    assert any("parseable datetime" in item for item in bad_result.missing)

    good_frame = _forecasting_frame()
    unconfirmed = score_compatibility(good_frame, get_application("forecasting"))
    assert unconfirmed.status.value == "needs_information"
    assert "datetime column" in unconfirmed.needs_confirmation

    roles = confirm_roles(
        infer_roles(good_frame),
        target="demand",
        features=["promo"],
        datetime_column="date",
        text_columns=[],
    )
    confirmed = score_compatibility(
        good_frame, get_application("forecasting"), roles=roles
    )
    assert confirmed.status.value == "ready"


def test_text_gate_requires_string_like_columns():
    no_text = pd.DataFrame({"label": ["a", "b"] * 10, "amount": range(20)})
    roles = confirm_roles(
        infer_roles(no_text),
        target="label",
        features=["amount"],
        text_columns=[],
    )
    unsupported = score_compatibility(
        no_text, get_application("sentiment_analysis"), roles=roles
    )
    assert unsupported.status.value == "unsupported"
    assert any("text" in item for item in unsupported.missing)

    with_text = pd.DataFrame(
        {
            "label": ["a", "b"] * 10,
                "review_text": [
                    f"customer review number {index} with several distinct words"
                    for index in range(20)
                ],
        }
    )
    text_roles = confirm_roles(
        infer_roles(with_text),
        target="label",
        features=["review_text"],
        text_columns=["review_text"],
    )
    ready = score_compatibility(
        with_text, get_application("sentiment_analysis"), roles=text_roles
    )
    assert ready.status.value == "ready"


def test_rank_applications_is_deterministic_and_covers_catalogue():
    frame = _classification_frame()
    first = rank_applications(frame)
    second = rank_applications(frame)

    assert len(first) == 16
    assert first == second
    assert first == sorted(first, key=lambda item: (-item.score, item.application_id))
