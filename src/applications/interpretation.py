from __future__ import annotations

from typing import Any

from .contracts import ApplicationSpec, ExecutionStatus

_METRIC_LABELS: dict[str, str] = {
    "quality_score": "Quality score",
    "missing_pct": "Missing values",
    "duplicate_rows": "Duplicate rows",
    "numeric_columns_summarized": "Numeric columns summarized",
    "categorical_columns_summarized": "Categorical columns summarized",
    "pair_count": "Numeric pairs",
    "strong_correlations": "Strong correlations",
    "average_abs_correlation": "Average absolute correlation",
    "numeric_pair_count": "Numeric pairs",
    "categorical_numeric_pair_count": "Category-to-numeric pairs",
    "categorical_pair_count": "Category-to-category pairs",
    "strong_relationships": "Strong relationships",
    "trend_count": "Numeric trends checked",
    "increasing_trends": "Increasing trends",
    "decreasing_trends": "Decreasing trends",
    "linear_trend_count": "Linear trends detected",
    "numeric_columns_checked": "Numeric columns checked",
    "outlier_count": "Outlier cells",
    "accuracy": "Accuracy",
    "precision_weighted": "Weighted precision",
    "recall_weighted": "Weighted recall",
    "f1_weighted": "Weighted F1",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "majority_class_baseline": "Majority-class baseline",
    "positive_label_prevalence": "Positive-class prevalence",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "mean_baseline_mae": "Mean-baseline MAE",
    "mean_baseline_rmse": "Mean-baseline RMSE",
    "mean_baseline_r2": "Mean-baseline R²",
    "inertia": "Inertia",
    "silhouette_score": "Silhouette score",
    "stability_adjusted_rand": "Seed stability (ARI)",
    "cluster_count": "Cluster count",
    "anomaly_count": "Flagged rows",
    "anomaly_rate": "Flagged rate",
    "mape": "MAPE",
    "mape_rows_used": "MAPE rows used",
    "naive_last_value_mae": "Naive-baseline MAE",
    "naive_last_value_rmse": "Naive-baseline RMSE",
}


def _format_value(value: Any) -> str:
    if value is None:
        return "not available"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)


def _metric_rows(metrics: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "name": _METRIC_LABELS.get(name, name.replace("_", " ").title()),
            "value": _format_value(value),
        }
        for name, value in metrics.items()
        if not name.endswith("_report")
    ]


def _headline(spec: ApplicationSpec, status: ExecutionStatus) -> str:
    if status == ExecutionStatus.SUCCESS:
        return f"{spec.name} completed with computed results."
    if status == ExecutionStatus.BLOCKED:
        return f"{spec.name} was blocked before execution."
    return f"{spec.name} could not be completed."


def _baseline_point(spec: ApplicationSpec, metrics: dict[str, Any]) -> str | None:
    if "majority_class_baseline" in metrics and "accuracy" in metrics:
        accuracy = float(metrics["accuracy"])
        baseline = float(metrics["majority_class_baseline"])
        difference = accuracy - baseline
        verdict = "above" if difference >= 0 else "below"
        return (
            f"Accuracy is {abs(difference):.4f} {verdict} the majority-class baseline "
            f"of {baseline:.4f}."
        )
    if "mean_baseline_rmse" in metrics and "rmse" in metrics:
        baseline = float(metrics["mean_baseline_rmse"])
        model = float(metrics["rmse"])
        verdict = "lower" if model <= baseline else "higher"
        return f"Model RMSE is {verdict} than the mean baseline."
    if "naive_last_value_mae" in metrics and "mae" in metrics:
        baseline = float(metrics["naive_last_value_mae"])
        model = float(metrics["mae"])
        verdict = "lower" if model <= baseline else "higher"
        return f"Trend-model MAE is {verdict} than the naive last-value baseline."
    _ = spec
    return None


def _specific_points(
    spec: ApplicationSpec,
    metrics: dict[str, Any],
    artifacts: dict[str, Any],
) -> list[str]:
    points: list[str] = []
    if spec.id == "correlation_analysis":
        strong = artifacts.get("strong_pairs", [])
        if isinstance(strong, list):
            points.append(
                f"{len(strong)} pair(s) meet the absolute correlation threshold of 0.6."
            )
    if spec.id == "trend_analysis":
        points.append(
            f"{int(metrics.get('increasing_trends', 0))} increasing and "
            f"{int(metrics.get('decreasing_trends', 0))} decreasing trend(s) were detected."
        )
    if spec.id == "outlier_detection":
        points.append(
            f"Outlier bounds were computed for {int(metrics.get('numeric_columns_checked', 0))} numeric column(s)."
        )
    if spec.id in {"segmentation", "text_theme_discovery"}:
        stability = metrics.get("stability_adjusted_rand")
        if stability is not None:
            points.append(
                f"Seed stability (adjusted Rand index) is {float(stability):.4f}."
            )
    if spec.id == "anomaly_detection":
        points.append(
            "Flagged positions are exploratory candidates and require owner review."
        )
    if spec.id == "forecasting":
        split = artifacts.get("split", {})
        if isinstance(split, dict):
            points.append(
                f"Chronological split used {int(split.get('train_rows', 0))} train and "
                f"{int(split.get('test_rows', 0))} test periods."
            )
    if spec.id in {"sentiment_analysis", "text_classification", "churn_analysis", "classification"}:
        positive = artifacts.get("positive_label")
        if positive is not None:
            points.append(f"Positive class: {positive}.")
    return points


def build_application_interpretation(
    spec: ApplicationSpec,
    status: ExecutionStatus,
    metrics: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    messages: list[str] | None = None,
) -> dict[str, Any]:
    """Build deterministic structured interpretation from computed execution outputs."""
    metrics = metrics or {}
    artifacts = artifacts or {}
    messages = messages or []
    baseline = _baseline_point(spec, metrics)
    points = [spec.purpose]
    points.extend(_specific_points(spec, metrics, artifacts))
    if baseline:
        points.append(baseline)
    points.extend(messages)
    return {
        "application_id": spec.id,
        "headline": _headline(spec, status),
        "summary": spec.purpose,
        "points": points,
        "metrics": _metric_rows(metrics),
        "warnings": list(messages),
        "artifacts": sorted(artifacts.keys()),
        "limitations": list(spec.limitations),
        "algorithm": spec.algorithm,
        "baseline_strategy": spec.baseline_strategy,
        "input_roles": list(spec.input_roles),
        "recommendation": (
            "Review the computed metrics and limitations before making decisions."
        ),
    }
