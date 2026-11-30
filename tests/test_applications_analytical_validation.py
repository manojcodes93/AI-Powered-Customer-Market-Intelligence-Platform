import inspect

import numpy as np
import pandas as pd
import pytest

from src.applications import executor as executor_module
from src.applications.catalogue import get_application, list_applications
from src.applications.compatibility import score_compatibility
from src.applications.contracts import (
    ApplicationApproval,
    ApplicationStatus,
    ExecutionStatus,
)
from src.applications.executor import execute_application
from src.data.roles import confirm_roles, infer_roles


EXPECTED_METADATA = {
    "data_quality_report": ("deterministic aggregate", "no model baseline", "summary"),
    "statistical_summary": ("descriptive statistics", "descriptive output", "numeric"),
    "correlation_analysis": ("pearson", "abs(r)", "matrix"),
    "univariate_eda": ("per-column", "descriptive output", "categorical"),
    "bivariate_eda": ("cramer", "descriptive output", "categorical_numeric_pairs"),
    "trend_analysis": ("period aggregation", "early-period", "periods"),
    "outlier_detection": ("iqr", "thresholds are deterministic", "bounds"),
    "classification": ("logistic regression", "majority-class", "confusion_matrix"),
    "regression": ("linear regression", "training-set mean", "residual_summary"),
    "segmentation": ("kmeans", "silhouette", "k_sweep"),
    "anomaly_detection": ("isolationforest", "contamination", "flagged_positions"),
    "forecasting": ("chronological", "naive last", "split"),
    "churn_analysis": ("logistic regression", "majority-class", "positive_label"),
    "sentiment_analysis": ("tf-idf", "majority-class", "confusion_matrix"),
    "text_classification": ("tf-idf", "majority-class", "per_class_metrics"),
    "text_theme_discovery": ("tf-idf kmeans", "silhouette", "top_terms_per_cluster"),
}


def _approved() -> ApplicationApproval:
    return ApplicationApproval(
        application_approved=True,
        target_confirmed=True,
        features_confirmed=True,
        model_training_approved=True,
    )


def _classification_frame(target: str = "label", duplicate: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "amount": list(range(40)),
            target: ["no", "yes"] * 20,
        }
    )
    if duplicate:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    return frame


def _classification_roles(frame: pd.DataFrame, target: str = "label"):
    return confirm_roles(
        infer_roles(frame),
        target=target,
        features=["amount"],
        text_columns=[],
    )


def _regression_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": list(range(30)),
            "noise": [index % 4 for index in range(30)],
            "segment_a": [float(index % 5) for index in range(30)],
            "target": [3 * index + (index % 4) for index in range(30)],
        }
    )


def _regression_roles(frame: pd.DataFrame):
    return confirm_roles(
        infer_roles(frame),
        target="target",
        features=["x", "noise", "segment_a"],
        text_columns=[],
    )


def _numeric_cluster_frame() -> pd.DataFrame:
    rows = []
    for center in (0.0, 10.0, 20.0):
        for index in range(10):
            rows.append(
                {
                    "x": center + (index % 3) * 0.25,
                    "y": center * 0.5 + (index % 4) * 0.2,
                }
            )
    return pd.DataFrame(rows)


def _numeric_roles(frame: pd.DataFrame, features: list[str]):
    return confirm_roles(
        infer_roles(frame),
        target=None,
        features=features,
        text_columns=[],
    )


def _forecast_frame(include_zero: bool = False) -> pd.DataFrame:
    dates = [timestamp.strftime("%Y-%m-%d") for timestamp in pd.date_range("2024-01-01", periods=40)]
    demand = [index + 1 for index in range(40)]
    if include_zero:
        demand[35] = 0
    return pd.DataFrame(
        {
            "date": dates,
            "demand": demand,
            "promo": [0, 1] * 20,
        }
    )


def _forecast_roles(frame: pd.DataFrame):
    return confirm_roles(
        infer_roles(frame),
        target="demand",
        features=["promo"],
        datetime_column="date",
        text_columns=[],
    )


def _trend_frame(valid: bool = True) -> pd.DataFrame:
    dates = (
        [f"2024-01-{day:02d}" for day in range(1, 7) for _ in range(2)]
        if valid
        else ["not-a-date"] * 12
    )
    amounts = [10 + day * 2 + repeat for day in range(1, 7) for repeat in range(2)]
    return pd.DataFrame({"date": dates, "amount": amounts})


def _outlier_frame() -> pd.DataFrame:
    return pd.DataFrame({"flat": [7.0] * 20})


def _bivariate_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": list(range(30)),
            "y": [index % 5 for index in range(30)],
            "segment": ["a", "b", "c"] * 10,
            "region": ["north", "south"] * 15,
        }
    )


def _text_frame(duplicate: bool = False) -> pd.DataFrame:
    texts = []
    labels = []
    for index in range(40):
        if index % 2 == 0:
            texts.append(f"review {index} great product fast shipping reliable")
            labels.append("positive")
        else:
            texts.append(f"review {index} poor quality slow delivery damaged")
            labels.append("negative")
    frame = pd.DataFrame({"review_text": texts, "label": labels})
    if duplicate:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    return frame


def _text_roles(frame: pd.DataFrame, with_target: bool = True):
    return confirm_roles(
        infer_roles(frame),
        target="label" if with_target else None,
        features=["review_text"] if with_target else [],
        text_columns=["review_text"],
    )


def _automatic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [f"2024-01-{index + 1:02d}" for index in range(20)],
            "amount": list(range(20)),
            "score": [index * 3 for index in range(20)],
            "plan": ["free", "paid"] * 10,
        }
    )


def _scenario(application_id: str):
    automatic_ids = {
        "data_quality_report",
        "statistical_summary",
        "correlation_analysis",
        "univariate_eda",
        "bivariate_eda",
        "trend_analysis",
        "outlier_detection",
    }
    if application_id in automatic_ids:
        return _automatic_frame(), None, {}
    if application_id in {"classification", "churn_analysis"}:
        frame = _classification_frame()
        return frame, _classification_roles(frame), {}
    if application_id == "regression":
        frame = _regression_frame()
        return frame, _regression_roles(frame), {}
    if application_id in {"segmentation", "anomaly_detection"}:
        frame = _numeric_cluster_frame()
        roles = _numeric_roles(frame, ["x", "y"])
        params = {"n_clusters": 3} if application_id == "segmentation" else {"contamination": 0.1}
        return frame, roles, params
    if application_id == "forecasting":
        frame = _forecast_frame()
        return frame, _forecast_roles(frame), {"period": "D"}
    frame = _text_frame()
    if application_id == "text_theme_discovery":
        return frame, _text_roles(frame, with_target=False), {"n_clusters": 2}
    return frame, _text_roles(frame), {}


def test_every_catalogue_entry_has_truthful_execution_metadata():
    specs = list_applications()

    assert len(specs) == 16
    assert {spec.id for spec in specs} == set(EXPECTED_METADATA)

    for spec in specs:
        algorithm_hint, baseline_hint, artifact_hint = EXPECTED_METADATA[spec.id]
        assert spec.algorithm.strip()
        assert spec.baseline_strategy.strip()
        assert spec.input_roles
        assert spec.output_artifacts
        assert spec.limitations
        assert algorithm_hint in spec.algorithm.lower()
        assert baseline_hint in spec.baseline_strategy.lower()
        assert artifact_hint in spec.output_artifacts
        assert all(isinstance(role, str) and role.strip() for role in spec.input_roles)
        assert all(isinstance(item, str) and item.strip() for item in spec.output_artifacts)


@pytest.mark.parametrize("application_id", [spec.id for spec in list_applications()])
def test_all_sixteen_applications_execute_once_on_small_synthetic_frames(application_id):
    frame, roles, params = _scenario(application_id)

    result = execute_application(application_id, frame, roles, _approved(), params=params)

    assert result.status is ExecutionStatus.SUCCESS
    assert result.metrics
    assert result.interpretation["application_id"] == application_id
    declared_artifacts = set(get_application(application_id).output_artifacts)
    assert declared_artifacts <= set(result.artifacts)


def test_classification_and_churn_report_balanced_stratified_binary_metrics_and_duplicates():
    source = inspect.getsource(executor_module._run_classification)
    assert 'class_weight="balanced"' in source
    assert "stratify=stratify" in source

    for application_id in ("classification", "churn_analysis"):
        frame = _classification_frame(target="churn_label", duplicate=True)
        roles = _classification_roles(frame, target="churn_label")

        result = execute_application(application_id, frame, roles, _approved())

        assert result.status is ExecutionStatus.SUCCESS
        assert result.artifacts["duplicate_rows_removed"] == 1
        assert any(
            "1 exact duplicate rows were removed before the split" in message
            for message in result.messages
        )
        split = result.artifacts["split_counts"]
        assert split["train_rows"] + split["test_rows"] == split["total_rows"]
        assert {"accuracy", "roc_auc", "pr_auc", "majority_class_baseline"} <= set(result.metrics)
        assert result.metrics["roc_auc"] is not None
        assert result.metrics["pr_auc"] is not None
        assert result.metrics["majority_class_baseline"] is not None
        if application_id == "churn_analysis":
            assert result.artifacts["positive_label"] == "yes"
            assert result.metrics["positive_label_prevalence"] is not None


def test_regression_reports_mean_baseline_residuals_and_null_r2_for_constant_target():
    source = inspect.getsource(executor_module._regression_metrics)
    assert "R² is null because the test target is constant." in source
    assert "constant_target" in source

    frame = _regression_frame()
    roles = _regression_roles(frame)
    result = execute_application("regression", frame, roles, _approved())

    assert result.status is ExecutionStatus.SUCCESS
    assert {"mae", "rmse", "r2", "mean_baseline_mae", "mean_baseline_rmse", "mean_baseline_r2"} <= set(result.metrics)
    assert {"mean", "std", "min", "max"} <= set(result.artifacts["residual_summary"])
    assert {"mae", "rmse", "r2"} <= set(result.artifacts["baseline_metrics"])

    messages = []
    metrics, baseline, residual = executor_module._regression_metrics(
        np.full(5, 3.0),
        np.full(5, 3.0),
        np.full(5, 3.0),
        messages,
    )
    assert metrics["r2"] is None
    assert baseline["r2"] is None
    assert metrics["mean_baseline_r2"] is None
    assert residual["std"] == 0.0
    assert any("R² is null" in message for message in messages)


def test_segmentation_reports_k_sweep_stability_and_valid_silhouette():
    frame = _numeric_cluster_frame()
    roles = _numeric_roles(frame, ["x", "y"])

    result = execute_application(
        "segmentation", frame, roles, _approved(), params={"n_clusters": 3}
    )

    assert result.status is ExecutionStatus.SUCCESS
    assert result.artifacts["k_sweep"]
    assert result.artifacts["stability"]["adjusted_rand_scores"]
    assert result.metrics["silhouette_score"] is not None
    assert result.metrics["stability_adjusted_rand"] is not None
    assert result.metrics["cluster_count"] == len(result.artifacts["cluster_sizes"])
    assert any(entry["silhouette"] is not None for entry in result.artifacts["k_sweep"])


def test_forecasting_uses_chronological_lag_baseline_and_accounts_for_mape_rows():
    source = inspect.getsource(executor_module._run_forecast)
    assert "Time-based validation was used; no random split was applied." in source
    assert "train_test_split" not in source

    frame = _forecast_frame(include_zero=True)
    roles = _forecast_roles(frame)
    result = execute_application("forecasting", frame, roles, _approved(), params={"period": "D"})

    assert result.status is ExecutionStatus.SUCCESS
    split = result.artifacts["split_details"]
    assert split["method"] == "chronological"
    assert split["train_max_time_before_test_min_time"] is True
    assert split["lag_used"] is True
    assert result.artifacts["lag_column"] == "demand_lag_1"
    assert result.artifacts["lag_column"] in split["feature_columns"]
    assert {"naive_last_value_mae", "naive_last_value_rmse", "naive_last_value_mape"} <= set(result.metrics)
    assert {"mae", "rmse", "mape"} <= set(result.artifacts["baseline_metrics"])
    assert result.metrics["mape_rows_used"] == 7
    assert result.artifacts["baseline_metrics"]["mape_rows_used"] == 7
    assert result.metrics["mape_rows_used"] < split["test_rows"]
    assert result.metrics["mape"] is not None
    assert any("no random split" in message.lower() for message in result.messages)


def test_trend_analysis_requires_parseable_datetime_and_reports_period_slope_direction():
    source = inspect.getsource(executor_module._trend_application)
    assert "No parseable datetime column is available" in source

    good = execute_application("trend_analysis", _trend_frame(), None, _approved())
    assert good.status is ExecutionStatus.SUCCESS
    assert len(good.artifacts["periods"]) == 6
    trend = good.artifacts["trends"]["date:amount"]
    assert trend["period_count"] == 6
    assert trend["direction"] in {"increasing", "decreasing", "stable"}
    assert trend["linear_direction"] in {"increasing", "decreasing", "stable"}
    assert isinstance(trend["linear_slope"], float)
    assert good.metrics["trend_count"] == 1

    bad_frame = _trend_frame(valid=False)
    gate = score_compatibility(bad_frame, get_application("trend_analysis"))
    assert gate.status is ApplicationStatus.UNSUPPORTED
    assert any("parseable datetime" in item for item in gate.missing)

    blocked = execute_application("trend_analysis", bad_frame, None, _approved())
    assert blocked.status is ExecutionStatus.BLOCKED
    assert any("unsupported" in message.lower() for message in blocked.messages)
    assert any("does not allow execution" in message for message in blocked.messages)


def test_outlier_detection_reports_mad_fallback_for_zero_iqr_column():
    result = execute_application("outlier_detection", _outlier_frame(), None, _approved())

    assert result.status is ExecutionStatus.SUCCESS
    assert result.metrics["mad_fallback_columns"] == 1
    assert result.artifacts["columns"]["flat"]["method"] == "mad_fallback"
    assert any("MAD bounds because the IQR was zero" in message for message in result.messages)


def test_bivariate_eda_reports_categorical_numeric_and_categorical_categorical_artifacts():
    result = execute_application("bivariate_eda", _bivariate_frame(), None, _approved())

    assert result.status is ExecutionStatus.SUCCESS
    assert result.artifacts["categorical_numeric_pairs"]
    assert result.artifacts["categorical_pairs"]
    assert result.artifacts["categorical_numeric_pairs"][0]["eta_squared"] is not None
    assert result.artifacts["categorical_pairs"][0]["cramers_v"] is not None
    assert result.metrics["categorical_numeric_pair_count"] >= 2
    assert result.metrics["categorical_pair_count"] == 1


def test_text_workflows_report_duplicates_min_df_binary_auc_and_label_confirmation(monkeypatch):
    base_vectorizer = executor_module.TfidfVectorizer
    observed_min_df = []

    def recording_vectorizer(*args, **kwargs):
        observed_min_df.append(kwargs.get("min_df"))
        return base_vectorizer(*args, **kwargs)

    monkeypatch.setattr(executor_module, "TfidfVectorizer", recording_vectorizer)
    frame = _text_frame(duplicate=True)

    classification = execute_application(
        "sentiment_analysis", frame, _text_roles(frame), _approved()
    )
    assert classification.status is ExecutionStatus.SUCCESS
    assert classification.artifacts["duplicate_rows_removed"] == 1
    assert any(
        "1 exact duplicate text rows were removed before the split" in message
        for message in classification.messages
    )
    assert observed_min_df and observed_min_df[0] == 1
    assert classification.metrics["roc_auc"] is not None
    assert classification.metrics["pr_auc"] is not None
    assert classification.metrics["majority_class_baseline"] is not None
    assert "owner-confirmed" in classification.artifacts["label_confirmation_report"]
    assert any("owner-confirmed" in message for message in classification.messages)

    source = inspect.getsource(executor_module._run_text_themes)
    assert "min_df = 2 if len(corpus) >= 10 else 1" in source
    observed_min_df.clear()

    themes = execute_application(
        "text_theme_discovery",
        frame,
        _text_roles(frame, with_target=False),
        _approved(),
        params={"n_clusters": 2},
    )
    assert themes.status is ExecutionStatus.SUCCESS
    assert themes.artifacts["duplicate_rows_removed"] == 1
    assert any(
        "1 exact duplicate text rows were removed before clustering" in message
        for message in themes.messages
    )
    assert observed_min_df and observed_min_df[0] == 2
