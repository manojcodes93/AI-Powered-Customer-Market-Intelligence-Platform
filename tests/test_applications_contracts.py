from src.applications.catalogue import APPLICATION_SPECS, get_application, list_applications
from src.applications.contracts import (
    ApplicationApproval,
    ApplicationCategory,
    ApplicationSpec,
    ApplicationStatus,
    CompatibilityResult,
    ExecutionResult,
    ExecutionStatus,
)


EXPECTED_IDS = [
    "data_quality_report",
    "statistical_summary",
    "correlation_analysis",
    "univariate_eda",
    "bivariate_eda",
    "trend_analysis",
    "outlier_detection",
    "classification",
    "regression",
    "segmentation",
    "anomaly_detection",
    "forecasting",
    "churn_analysis",
    "sentiment_analysis",
    "text_classification",
    "text_theme_discovery",
]


def test_catalogue_contains_exact_application_ids():
    assert [spec.id for spec in APPLICATION_SPECS] == EXPECTED_IDS
    assert [spec.id for spec in list_applications()] == EXPECTED_IDS


def test_automatic_applications_do_not_require_approval_or_training():
    automatic = [
        spec for spec in APPLICATION_SPECS if spec.category == ApplicationCategory.AUTOMATIC
    ]
    assert len(automatic) == 7
    assert all(not spec.requires_approval for spec in automatic)
    assert all(not spec.is_model_based for spec in automatic)
    assert all(spec.metrics for spec in automatic)


def test_supervised_applications_require_confirmation_and_approval():
    supervised_ids = {
        "classification",
        "regression",
        "churn_analysis",
        "sentiment_analysis",
        "text_classification",
    }
    for spec in APPLICATION_SPECS:
        if spec.id in supervised_ids:
            assert spec.requires_target
            assert spec.requires_confirmed_features
            assert spec.requires_approval
            assert spec.is_model_based
    assert get_application("churn_analysis").requires_binary_target


def test_model_applications_require_training_approval_and_text_flags():
    model_ids = {
        "classification",
        "regression",
        "segmentation",
        "anomaly_detection",
        "forecasting",
        "churn_analysis",
        "sentiment_analysis",
        "text_classification",
        "text_theme_discovery",
    }
    for spec in APPLICATION_SPECS:
        if spec.id in model_ids:
            assert spec.is_model_based
            assert spec.requires_approval
    assert get_application("forecasting").requires_datetime
    for app_id in {"sentiment_analysis", "text_classification", "text_theme_discovery"}:
        assert get_application(app_id).min_text_columns == 1


def test_unknown_application_id_raises_key_error():
    try:
        get_application("not_a_real_application")
    except KeyError as exc:
        assert "not_a_real_application" in str(exc)
    else:
        raise AssertionError("Expected KeyError")


def test_pydantic_models_validate_and_use_independent_defaults():
    spec = ApplicationSpec(
        id="unit",
        name="Unit",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Testing defaults",
    )
    spec.metrics.append("temporary")
    other = ApplicationSpec(
        id="unit2",
        name="Unit 2",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Testing defaults",
    )
    assert other.metrics == []

    result = CompatibilityResult(
        application_id="unit",
        status=ApplicationStatus.UNSUPPORTED,
        score=0.1,
    )
    assert result.status is ApplicationStatus.UNSUPPORTED
    assert result.missing == []

    execution = ExecutionResult(
        application_id="unit",
        status=ExecutionStatus.SUCCESS,
    )
    assert execution.status is ExecutionStatus.SUCCESS
    assert ApplicationApproval().model_training_approved is False
