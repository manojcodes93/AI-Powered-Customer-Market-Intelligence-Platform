# MarketMind Application Catalogue

> **Status:** This catalogue matches the 16 application ids in `src/applications/catalogue.py` and the gates in `src/applications/executor.py`. Implementations are unit-tested and were exercised end to end on owner-approved local synthetic datasets; no real-dataset performance is claimed.

MarketMind separates automatic analysis from predefined applications:

- **Automatic applications** (`category="automatic"`) are deterministic, non-model workflows. They still require compatibility `ready` or `limited`, but the executor does not require `application_approved` for them.
- **All other applications** require explicit application approval. Model-based applications also require separate model-training approval.

Compatibility scores are computed by Python rules only. A score is a **feasibility indicator**, not prediction accuracy, not probability of success, and never a Groq output.

## 1. Common contracts

`src/applications/contracts.py` defines:

- `ApplicationSpec`: id, name, category, purpose, minimum rows/numeric/text columns, role requirements, approval flags, metrics, and limitations.
- `CompatibilityResult`: application id, status, score, reasons, missing items, and confirmation needs.
- `ApplicationApproval`: `application_approved`, `target_confirmed`, `features_confirmed`, `model_training_approved` (all default `False`).
- `ExecutionResult`: application id, status (`success`, `blocked`, `error`), metrics, artifacts, and messages.

Status labels returned by `compatibility.py`:

| Status | Meaning in code |
|---|---|
| `ready` | All hard gates passed and score ≥ 0.75. |
| `limited` | Hard gates passed but score < 0.75. |
| `needs_information` | Shape is compatible but target/feature/datetime/text confirmation is missing; score is 0.6. |
| `unsupported` | A hard gate failed; score is capped at 0.2 and execution is blocked. |

## 2. Exact catalogue ids

| id | Category | Hard eligibility inputs | Approval flags in spec | Metrics in spec |
|---|---|---|---|---|
| `data_quality_report` | automatic | ≥1 row | none | `missing_pct`, `duplicate_rows`, `quality_score` |
| `statistical_summary` | automatic | ≥2 rows | none | `numeric_columns_summarized`, `categorical_columns_summarized` |
| `correlation_analysis` | automatic | ≥3 rows, ≥2 numeric columns | none | `pair_count`, `strong_correlations`, `average_abs_correlation` |
| `univariate_eda` | automatic | ≥2 rows | none | `numeric_columns_summarized`, `categorical_columns_summarized` |
| `bivariate_eda` | automatic | ≥3 rows, ≥2 numeric columns | none | `numeric_pair_count`, `strong_relationships` |
| `trend_analysis` | automatic | ≥3 rows, ≥1 numeric column | none | `trend_count`, `increasing_trends`, `decreasing_trends` |
| `outlier_detection` | automatic | ≥4 rows, ≥1 numeric column | none | `numeric_columns_checked`, `outlier_count` |
| `classification` | classification | ≥20 rows, target, features | `requires_approval`, `is_model_based`, target/features confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted` |
| `regression` | regression | ≥20 rows, ≥1 numeric column, target, features | `requires_approval`, `is_model_based`, target/features confirmation | `mae`, `rmse`, `r2`, `mean_baseline_mae` |
| `segmentation` | segmentation | ≥10 rows, ≥1 numeric column, features | `requires_approval`, `is_model_based`, feature confirmation | `silhouette_score`, `inertia` |
| `anomaly_detection` | anomaly | ≥10 rows, ≥1 numeric column, features | `requires_approval`, `is_model_based`, feature confirmation | `anomaly_count`, `anomaly_rate` |
| `forecasting` | forecasting | ≥10 rows, ≥1 numeric column, target, parseable datetime | `requires_approval`, `is_model_based`, target/features/datetime confirmation | `mae`, `rmse`, `mape`, `naive_last_value_mae` |
| `churn_analysis` | churn | ≥20 rows, binary target, features | `requires_approval`, `is_model_based`, target/features confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `pr_auc`, `majority_class_baseline` |
| `sentiment_analysis` | text | ≥20 rows, ≥1 text column, target, features | `requires_approval`, `is_model_based`, target/features/text confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `majority_class_baseline` |
| `text_classification` | text | ≥20 rows, ≥1 text column, target, features | `requires_approval`, `is_model_based`, target/features/text confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `majority_class_baseline` |
| `text_theme_discovery` | text | ≥10 rows, ≥1 text column | `requires_approval`, `is_model_based`, text confirmation | `cluster_count` |

`get_application(application_id)` raises `KeyError` for unknown ids. `list_applications()` returns the catalogue in the order above.

## 3. Executor approval gates

`execute_application()` checks gates before execution in this order:

1. Compatibility must be `ready` or `limited`; otherwise the result is `blocked`.
2. If `spec.category != AUTOMATIC`, `approval.application_approved` must be `True`.
3. If `spec.is_model_based`, `approval.model_training_approved` must be `True`.
4. If `spec.requires_target`, `target_confirmed` and `features_confirmed` must be `True`, and `roles.target` plus `roles.features` must exist.
5. If `spec.requires_confirmed_features`, `features_confirmed` must be `True` and `roles.features` must exist.
6. Confirmed target, feature, and datetime columns must be present in the current frame.
7. If `spec.requires_datetime`, `roles.datetime_column` must be set and parseable.
8. If `spec.min_text_columns > 0`, at least one confirmed text column must be present.
9. Execution exceptions return `ExecutionStatus.ERROR`; no traceback or raw data is exposed in the result.

Cleaning approval does not satisfy any of these gates. A new application approval does not authorize later applications.

## 4. Deterministic compatibility scoring

`score_compatibility()` uses only local computed inputs: frame shape, schema types, inferred or confirmed roles, quality/completeness, numeric/text/datetime parse checks, target cardinality, binary-target checks, and confirmed-target type checks. Regression and forecasting reject categorical or low-cardinality confirmed targets; classification, churn, and text applications reject confirmed targets with more than 30 distinct values. Inferred target candidates that have not been confirmed are not type-gated; they still require owner confirmation.

Base score:

```text
row_factor = min(rows / spec.min_rows, 3) / 3
score = 0.55 + 0.20 * row_factor + 0.15 * completeness + 0.10 * quality_component
```

Then:

- Any hard-gate failure → `unsupported`, score `min(0.2, base_score * 0.2)`.
- Missing confirmations → `needs_information`, score `0.6`.
- Otherwise `ready` if score ≥ 0.75, else `limited` with score at least `0.4`.

`rank_applications()` applies this to all 16 specs and sorts by descending score, then application id.

## 5. Execution implementations

| Application(s) | Implementation detail | Limitations reported |
|---|---|---|
| `data_quality_report` | Computes row/column counts, missing cells/percentage, duplicate rows, per-column missingness and uniqueness; aggregate artifacts only. | No raw rows in artifacts. |
| `statistical_summary`, `univariate_eda` | Numeric summaries and categorical/unique counts. | Descriptive only. |
| `correlation_analysis`, `bivariate_eda` | Pearson correlations over numeric columns; strong-pair threshold `abs(r) >= 0.6`. | Linear association only; no causal claim. |
| `trend_analysis` | Resolves a datetime column from confirmed roles or name/value heuristics; compares early/late halves of numeric series. | Automatic trend path may infer datetime-like columns; confirmed role is preferred. |
| `outlier_detection` | 1.5×IQR bounds per numeric column. | Outliers are not removed by this application. |
| `classification`, `churn_analysis` | Logistic regression pipeline with median/constant imputation, scaling, one-hot encoding, stratified 75/25 split where valid. Binary metrics include `pr_auc` and `majority_class_baseline`. | Requires owner-confirmed target and features; class quality matters. |
| `regression` | Linear regression pipeline with mean-baseline MAE. | Extrapolation and target skew are not resolved. |
| `segmentation` | KMeans with median imputation and scaling on confirmed numeric features; silhouette reported when valid. | Clusters require business interpretation. |
| `anomaly_detection` | IsolationForest on confirmed numeric features; default contamination 0.05, configurable via `params`. | Flags are exploratory, not verified errors. |
| `forecasting` | Aggregates confirmed datetime/target to `D`, `W`, `M`, or `H`, sorts chronologically, uses 80/20 time split and last-value naive baseline. | No random split; horizon/seasonality assumptions remain. |
| `sentiment_analysis`, `text_classification` | TF-IDF plus logistic regression over confirmed text columns; uses the shared confirmed-target gate. | Labels must be owner-confirmed before interpretation. |
| `text_theme_discovery` | TF-IDF plus KMeans over confirmed text columns; reports top terms per cluster. | Exploratory only; themes are not confirmed labels. |

## 6. Current boundaries

- The generic executor uses scikit-learn directly; it does not call the legacy `src/models/` modules from the prior Olist scope.
- Text applications require `features_confirmed` through the shared `requires_target` gate even though text input is read from `roles.text_columns`.
- Forecasting requires a confirmed datetime and numeric target; no random split path exists.
- All 16 catalogue entries were exercised on approved local synthetic datasets with 0 execution errors; these are pipeline-validation results, not real-world performance.
- No application result has been validated on owner-approved real datasets. Historical Olist metrics are not validation of this catalogue.
