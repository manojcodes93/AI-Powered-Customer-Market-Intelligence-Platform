from .contracts import ApplicationCategory, ApplicationSpec


APPLICATION_SPECS: tuple[ApplicationSpec, ...] = (
    ApplicationSpec(
        id="data_quality_report",
        name="Data Quality Report",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Report completeness, duplication, and column-level quality aggregates.",
        min_rows=1,
        metrics=["missing_pct", "duplicate_rows", "quality_score"],
        limitations=["Reports aggregates only and never modifies the source dataset."],
    ),
    ApplicationSpec(
        id="statistical_summary",
        name="Statistical Summary",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Summarize numeric distributions and categorical cardinality.",
        min_rows=2,
        metrics=["numeric_columns_summarized", "categorical_columns_summarized"],
        limitations=["Summaries are descriptive and do not establish causal relationships."],
    ),
    ApplicationSpec(
        id="correlation_analysis",
        name="Correlation Analysis",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Compute deterministic Pearson correlations between numeric columns.",
        min_rows=3,
        min_numeric_features=2,
        metrics=["pair_count", "strong_correlations", "average_abs_correlation"],
        limitations=["Pearson correlation measures linear association only."],
    ),
    ApplicationSpec(
        id="univariate_eda",
        name="Univariate EDA",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Describe each column independently with aggregate distribution measures.",
        min_rows=2,
        metrics=["numeric_columns_summarized", "categorical_columns_summarized"],
        limitations=["Univariate summaries ignore relationships between columns."],
    ),
    ApplicationSpec(
        id="bivariate_eda",
        name="Bivariate EDA",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Summarize pairwise numeric relationships and column-type combinations.",
        min_rows=3,
        min_numeric_features=2,
        metrics=["numeric_pair_count", "strong_relationships"],
        limitations=["Pairwise summaries do not control for other columns."],
    ),
    ApplicationSpec(
        id="trend_analysis",
        name="Trend Analysis",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Compare early and late period means for numeric measures over time.",
        min_rows=3,
        min_numeric_features=1,
        metrics=["trend_count", "increasing_trends", "decreasing_trends"],
        limitations=["A datetime-like column is inferred when no datetime role is confirmed."],
    ),
    ApplicationSpec(
        id="outlier_detection",
        name="Outlier Detection",
        category=ApplicationCategory.AUTOMATIC,
        purpose="Count numeric values outside deterministic 1.5*IQR bounds.",
        min_rows=4,
        min_numeric_features=1,
        metrics=["numeric_columns_checked", "outlier_count"],
        limitations=["IQR bounds are univariate and may flag valid extreme values."],
    ),
    ApplicationSpec(
        id="classification",
        name="Classification",
        category=ApplicationCategory.CLASSIFICATION,
        purpose="Train an approved supervised classifier for a confirmed categorical target.",
        min_rows=20,
        requires_target=True,
        requires_confirmed_features=True,
        requires_approval=True,
        is_model_based=True,
        metrics=[
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
        ],
        limitations=["Requires owner-confirmed target and feature columns."],
    ),
    ApplicationSpec(
        id="regression",
        name="Regression",
        category=ApplicationCategory.REGRESSION,
        purpose="Train an approved supervised regression model for a confirmed numeric target.",
        min_rows=20,
        min_numeric_features=1,
        requires_target=True,
        requires_confirmed_features=True,
        requires_approval=True,
        is_model_based=True,
        metrics=["mae", "rmse", "r2", "mean_baseline_mae"],
        limitations=["Requires owner-confirmed target and feature columns."],
    ),
    ApplicationSpec(
        id="segmentation",
        name="Segmentation",
        category=ApplicationCategory.SEGMENTATION,
        purpose="Group rows into clusters using confirmed numeric features.",
        min_rows=10,
        min_numeric_features=1,
        requires_confirmed_features=True,
        requires_approval=True,
        is_model_based=True,
        metrics=["silhouette_score", "inertia"],
        limitations=["Cluster labels are model outputs and require business interpretation."],
    ),
    ApplicationSpec(
        id="anomaly_detection",
        name="Anomaly Detection",
        category=ApplicationCategory.ANOMALY,
        purpose="Flag unusual rows from confirmed numeric features.",
        min_rows=10,
        min_numeric_features=1,
        requires_confirmed_features=True,
        requires_approval=True,
        is_model_based=True,
        metrics=["anomaly_count", "anomaly_rate"],
        limitations=["Flags are exploratory and are not verified errors."],
    ),
    ApplicationSpec(
        id="forecasting",
        name="Forecasting",
        category=ApplicationCategory.FORECASTING,
        purpose="Fit a chronological time trend on an aggregated numeric target.",
        min_rows=10,
        min_numeric_features=1,
        requires_target=True,
        requires_datetime=True,
        requires_approval=True,
        is_model_based=True,
        metrics=["mae", "rmse", "mape", "naive_last_value_mae"],
        limitations=["Uses time-based validation only and assumes the confirmed period grain."],
    ),
    ApplicationSpec(
        id="churn_analysis",
        name="Churn Analysis",
        category=ApplicationCategory.CHURN,
        purpose="Train an approved classifier for a confirmed binary churn target.",
        min_rows=20,
        requires_target=True,
        requires_confirmed_features=True,
        requires_binary_target=True,
        requires_approval=True,
        is_model_based=True,
        metrics=[
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "pr_auc",
            "majority_class_baseline",
        ],
        limitations=["Requires an owner-confirmed binary target and feature columns."],
        execution_note="Executes through the approved supervised classification runner with churn-specific binary metrics.",
    ),
    ApplicationSpec(
        id="sentiment_analysis",
        name="Sentiment Analysis",
        category=ApplicationCategory.TEXT,
        purpose="Train an approved text classifier for confirmed sentiment labels.",
        min_rows=20,
        min_text_columns=1,
        requires_target=True,
        requires_confirmed_features=True,
        requires_approval=True,
        is_model_based=True,
        metrics=[
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "majority_class_baseline",
        ],
        limitations=["Labels must be owner-confirmed before results are interpreted."],
        execution_note="Executes through the approved TF-IDF text classification runner using owner-confirmed labels.",
    ),
    ApplicationSpec(
        id="text_classification",
        name="Text Classification",
        category=ApplicationCategory.TEXT,
        purpose="Train an approved classifier for confirmed text labels.",
        min_rows=20,
        min_text_columns=1,
        requires_target=True,
        requires_confirmed_features=True,
        requires_approval=True,
        is_model_based=True,
        metrics=[
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "majority_class_baseline",
        ],
        limitations=["Labels must be owner-confirmed before results are interpreted."],
    ),
    ApplicationSpec(
        id="text_theme_discovery",
        name="Text Theme Discovery",
        category=ApplicationCategory.TEXT,
        purpose="Discover exploratory clusters of similar documents from confirmed text.",
        min_rows=10,
        min_text_columns=1,
        requires_approval=True,
        is_model_based=True,
        metrics=["cluster_count"],
        limitations=["Exploratory only; clusters are not owner-confirmed labels."],
    ),
)

_SPECS_BY_ID = {spec.id: spec for spec in APPLICATION_SPECS}


def get_application(application_id: str) -> ApplicationSpec:
    """Return one application contract or raise KeyError for an unknown id."""
    try:
        return _SPECS_BY_ID[application_id]
    except KeyError:
        raise KeyError(f"Unknown application id: {application_id}") from None


def list_applications() -> list[ApplicationSpec]:
    """Return all predefined application contracts in catalogue order."""
    return list(APPLICATION_SPECS)


def implementation_summary() -> list[dict[str, str]]:
    """Return implementation status for every catalogue entry."""
    return [
        {
            "application_id": spec.id,
            "implementation_status": spec.implementation_status,
            "execution_note": spec.execution_note or "Dedicated executor branch.",
        }
        for spec in APPLICATION_SPECS
    ]
