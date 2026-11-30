# MarketMind Application Catalogue

> **Status:** This catalogue matches the 16 application ids in `src/applications/catalogue.py` and the gates in `src/applications/executor.py`. The current Application Intelligence and Analytical Quality Improvement workstream adds truthful metadata, role-specific warnings, compatibility fingerprints, and deterministic result interpretations. Implementations are unit-tested and were exercised end to end on owner-approved local synthetic datasets; no real-dataset performance is claimed.

MarketMind separates automatic analysis from predefined applications:

- **Automatic applications** (`category="automatic"`) are deterministic, non-model workflows. They still require compatibility `ready` or `limited`, but the executor does not require `application_approved` for them.
- **All other applications** require explicit application approval. Model-based applications also require separate model-training approval.

Compatibility scores are computed by Python rules only. A score is a **feasibility indicator**, not prediction accuracy, not probability of success, and never a Groq output.

## 1. Common contracts

`src/applications/contracts.py` defines:

- `ApplicationSpec`: id, name, category, purpose, minimum rows/columns/numeric/text columns, role requirements, approval flags, metrics, limitations, `implementation_status`, `algorithm`, `baseline_strategy`, `input_roles`, `output_artifacts`, and optional `execution_note`.
- `CompatibilityResult`: application id, status, score, reasons, missing items, confirmation needs, warnings, and a deterministic `fingerprint`.
- `ApplicationApproval`: `application_approved`, `target_confirmed`, `features_confirmed`, `model_training_approved` (all default `False`).
- `ExecutionResult`: application id, status (`success`, `blocked`, `error`), metrics, artifacts, messages, and deterministic `interpretation`.

Status labels returned by `compatibility.py`:

| Status | Meaning in code |
|---|---|
| `ready` | All hard gates passed, score ≥ 0.75, and no analytical warnings. |
| `limited` | Hard gates passed but score < 0.75 or warnings are present; score is at least 0.35. |
| `needs_information` | Shape is compatible but target/feature/datetime/text confirmation is missing; score is capped at 0.6. |
| `unsupported` | A hard gate failed; score is capped at 0.2 and execution is blocked. |

## 2. Exact catalogue ids

| id | Category | Hard eligibility inputs | Approval flags in spec | Metrics in spec |
|---|---|---|---|---|
| `data_quality_report` | automatic | ≥1 row | none | `missing_pct`, `duplicate_rows`, `quality_score` |
| `statistical_summary` | automatic | ≥2 rows | none | `numeric_columns_summarized`, `categorical_columns_summarized` |
| `correlation_analysis` | automatic | ≥3 rows, ≥2 numeric columns | none | `pair_count`, `strong_correlations`, `average_abs_correlation` |
| `univariate_eda` | automatic | ≥2 rows | none | `numeric_columns_summarized`, `categorical_columns_summarized` |
| `bivariate_eda` | automatic | ≥3 rows, ≥2 columns; numeric, categorical, and datetime pairs are handled by type | none | `numeric_pair_count`, `categorical_numeric_pair_count`, `categorical_pair_count`, `strong_relationships` |
| `trend_analysis` | automatic | ≥3 rows, ≥1 numeric column, parseable datetime (confirmation required for execution) | none | `trend_count`, `increasing_trends`, `decreasing_trends`, `linear_trend_count` |
| `outlier_detection` | automatic | ≥4 rows, ≥1 numeric column | none | `numeric_columns_checked`, `outlier_count` |
| `classification` | classification | ≥20 rows, target, features | `requires_approval`, `is_model_based`, target/features confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `roc_auc`, `pr_auc`, `majority_class_baseline` |
| `regression` | regression | ≥20 rows, ≥1 numeric column, target, features | `requires_approval`, `is_model_based`, target/features confirmation | `mae`, `rmse`, `r2`, `mean_baseline_mae`, `mean_baseline_rmse`, `mean_baseline_r2` |
| `segmentation` | segmentation | ≥10 rows, ≥1 numeric column, features | `requires_approval`, `is_model_based`, feature confirmation | `silhouette_score`, `inertia`, `stability_adjusted_rand`, `cluster_count` |
| `anomaly_detection` | anomaly | ≥10 rows, ≥1 numeric column, features | `requires_approval`, `is_model_based`, feature confirmation | `anomaly_count`, `anomaly_rate` |
| `forecasting` | forecasting | ≥10 rows, ≥1 numeric column, target, parseable datetime | `requires_approval`, `is_model_based`, target/datetime confirmation | `mae`, `rmse`, `mape`, `mape_rows_used`, `naive_last_value_mae`, `naive_last_value_rmse` |
| `churn_analysis` | churn | ≥20 rows, binary target, features | `requires_approval`, `is_model_based`, target/features confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `roc_auc`, `pr_auc`, `majority_class_baseline`, `positive_label_prevalence` |
| `sentiment_analysis` | text | ≥20 rows, ≥1 text column, target, features | `requires_approval`, `is_model_based`, target/features/text confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `roc_auc`, `pr_auc`, `majority_class_baseline` |
| `text_classification` | text | ≥20 rows, ≥1 text column, target, features | `requires_approval`, `is_model_based`, target/features/text confirmation | `accuracy`, `precision_weighted`, `recall_weighted`, `f1_weighted`, `roc_auc`, `pr_auc`, `majority_class_baseline` |
| `text_theme_discovery` | text | ≥10 rows, ≥1 text column | `requires_approval`, `is_model_based`, text confirmation | `cluster_count`, `silhouette_score`, `stability_adjusted_rand` |

`get_application(application_id)` raises `KeyError` for unknown ids. `list_applications()` returns the catalogue in the order above.

### Authoritative metadata for all 16 applications

`get_application(id)` and `implementation_summary()` are the source of truth for the fields below. The declared `limitations`, `input_roles`, and principal `output_artifacts` are also shown in the dashboard's **Contract and methodology** and **Limitations** sections. Additional execution-specific artifact keys may appear in the saved result JSON.

| id | `implementation_status` | `algorithm` | `baseline_strategy` | Limitations summary |
|---|---|---|---|---|
| `data_quality_report` | implemented | Deterministic aggregate counts and quality score | No model baseline; direct dataset measurements | Aggregates only; does not modify the source dataset. |
| `statistical_summary` | implemented | Pandas descriptive statistics with deterministic numeric parsing | No predictive baseline; descriptive output only | Descriptive only; no causal claim. |
| `correlation_analysis` | implemented | Pairwise Pearson correlation with constant-column exclusion | Strength threshold `abs(r) >= 0.6` | Linear association only; no p-values or causal claims. |
| `univariate_eda` | implemented | Per-column descriptive statistics | No predictive baseline; descriptive output only | Ignores relationships between columns. |
| `bivariate_eda` | implemented | Pearson correlation, ANOVA eta-squared, and Cramer's V by column-type pair | No predictive baseline; descriptive output only | Pairwise summaries do not control for other columns. |
| `trend_analysis` | implemented | Period aggregation with early/late mean comparison and linear slope | Early-period mean is the naive late-period baseline | Requires a confirmed or unambiguous datetime; associational only. |
| `outlier_detection` | implemented | 1.5×IQR bounds with MAD fallback | Deterministic robust bounds | Univariate bounds may flag valid extremes. |
| `classification` | implemented | Class-weighted logistic regression with median/one-hot preprocessing | Majority-class accuracy; binary ROC-AUC and PR-AUC | Requires confirmed target/features; AUC is binary-only. |
| `regression` | implemented | Linear regression with median/one-hot preprocessing and duplicate removal | Training-set mean predictor for MAE, RMSE, and R² | Requires confirmed target/features; R² is null for a constant test target. |
| `segmentation` | implemented | KMeans with scaling, k sweep, fixed seeds, and ARI stability check | Silhouette against alternative k; no supervised baseline | Numeric features only; clusters require business interpretation. |
| `anomaly_detection` | implemented | IsolationForest on scaled numeric features with fixed seed | Flag rate constrained by contamination | Flags are exploratory; contamination is an assumed prior. |
| `forecasting` | implemented | Time-index linear trend with lag-1 feature and chronological holdout | Naive last observed training value | Time-based validation only; MAPE ignores zero actual periods. |
| `churn_analysis` | implemented | Class-weighted logistic regression with stratified split and binary ranking metrics | Majority-class accuracy/prevalence; ROC-AUC and PR-AUC | Requires a confirmed binary target; positive-label ambiguity requires confirmation. |
| `sentiment_analysis` | implemented | TF-IDF with class-weighted logistic regression and stratified split | Majority-class accuracy; binary ROC-AUC and PR-AUC | Labels must be owner-confirmed; AUC is binary-only. |
| `text_classification` | implemented | TF-IDF with class-weighted logistic regression and stratified split | Majority-class accuracy; binary ROC-AUC and PR-AUC | Labels must be owner-confirmed; AUC is binary-only. |
| `text_theme_discovery` | implemented | TF-IDF KMeans with min_df filtering, k sweep, fixed seeds, and ARI stability check | Silhouette against alternative k; no supervised baseline | Exploratory only; k sensitivity and diagnostics, not confirmed labels. |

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

`score_compatibility()` uses only local computed inputs: frame shape, schema types, inferred or confirmed roles, quality/completeness, numeric/text/datetime parse checks, target cardinality, binary-target checks, and confirmed-target type checks. It also enforces `min_columns` and returns role-specific warnings for missing features or targets, class imbalance, small minority classes, high target cardinality, constant numeric columns, few distinct time periods, short or duplicate text, and missing-heavy columns. Regression and forecasting reject categorical or low-cardinality confirmed targets; classification, churn, and text applications reject confirmed targets with more than 30 distinct values. Inferred target candidates that have not been confirmed are not type-gated; they still require owner confirmation.

Base score:

```text
row_factor = min(rows / spec.min_rows, 3) / 3
base_score = 0.55 + 0.20 * row_factor + 0.15 * completeness + 0.10 * quality_component
adjusted_score = max(0, base_score - min(0.15, 0.03 * warning_count))
```

Then:

- Any hard-gate failure → `unsupported`, score `min(0.2, adjusted_score * 0.2)`.
- Missing confirmations → `needs_information`, score capped at `0.6`.
- Otherwise `ready` only if score ≥ 0.75 and there are no warnings; otherwise `limited` with score at least `0.35`.
- The result carries a SHA-256 `fingerprint` of the application id, frame shape, columns, missing counts, dtypes, and confirmed roles. `refresh_compatibility()` recomputes caller-supplied results whose fingerprint is stale. `execute_application()` goes further and recomputes eligibility from the current dataset on every run, so stale or forged caller-supplied scores cannot bypass hard gates.

`rank_applications()` applies this to all 16 specs and sorts by descending score, then application id.

## 5. Execution implementations

| Application(s) | Implementation detail | Limitations reported |
|---|---|---|
| `data_quality_report` | Computes row/column counts, missing cells/percentage, duplicate rows, per-column missingness and uniqueness; aggregate artifacts only. | No raw rows in artifacts. |
| `statistical_summary`, `univariate_eda` | Numeric summaries and categorical/unique counts. | Descriptive only. |
| `correlation_analysis`, `bivariate_eda` | Pearson correlations with strong-pair threshold `abs(r) >= 0.6`; bivariate EDA also reports category-to-numeric eta-squared and categorical Cramer's V. | Association only; pairwise summaries do not control for other columns. |
| `trend_analysis` | Requires a confirmed or unambiguous parseable datetime; aggregates periods, compares early/late means, reports period slopes, and records skipped columns. | Associational only; weak when few periods exist. |
| `outlier_detection` | 1.5×IQR bounds per numeric column with a MAD fallback for zero-IQR columns. | Outliers are not removed; valid extremes may be flagged. |
| `classification`, `churn_analysis` | Class-weighted logistic regression with preprocessing, exact duplicate removal, stratified split where valid, per-class metrics, a deterministic positive label for binary tasks, ROC-AUC, PR-AUC, and majority-class baseline. | Requires owner-confirmed target and features; AUC metrics are binary-only; small/imbalanced classes are unstable. |
| `regression` | Linear regression pipeline with exact duplicate removal, mean-baseline MAE/RMSE/R², and a residual summary. | Extrapolation, skew, and a constant test target are not resolved. |
| `segmentation` | KMeans with scaling, k sweep, fixed-seed ARI stability, and centers transformed back to the original feature scale. | Numeric features only; clusters require business interpretation. |
| `anomaly_detection` | IsolationForest on confirmed numeric features; default contamination 0.05, configurable via `params`. | Flags are exploratory, not verified errors. |
| `forecasting` | Aggregates confirmed datetime/target, adds a lag-1 feature, sorts chronologically, uses an 80/20 time split, and reports naive last-value MAE/RMSE with explicit MAPE row accounting. | No random split; horizon/seasonality assumptions remain; MAPE is null when no nonzero actual periods exist. |
| `sentiment_analysis`, `text_classification` | Normalizes and deduplicates text, uses TF-IDF with `min_df` filtering/fallback, class-weighted logistic regression, stratified split where valid, ROC-AUC/PR-AUC for binary labels, and majority-class baseline. | Labels must be owner-confirmed; small or duplicated text datasets may be limited. |
| `text_theme_discovery` | Normalizes and deduplicates text, uses TF-IDF with `min_df` filtering/fallback, KMeans with k sweep and fixed-seed ARI stability, and reports top terms per cluster. | Exploratory only; themes are not confirmed labels and k is a modeling choice. |
| All applications | `ExecutionResult.interpretation` is built deterministically from spec metadata, computed metrics, artifacts, and messages; the dashboard renders it with `interpretation_lines()`. | Interpretation is a summary of computed output, not a new metric or a Groq result. |

## 6. Current boundaries

- The generic executor uses scikit-learn directly; it does not call the legacy `src/models/` modules from the prior Olist scope.
- Text applications require `features_confirmed` through the shared `requires_target` gate even though text input is read from `roles.text_columns`.
- Forecasting requires a confirmed datetime and numeric target; no random split path exists.
- All 16 catalogue entries were exercised on approved local synthetic datasets with 0 execution errors; these are pipeline-validation results, not real-world performance.
- The current milestone added `tests/test_applications_analytical_validation.py`, `tests/test_applications_interpretation.py`, `tests/test_applications_compatibility_intelligence.py`, and `tests/test_dashboard_presentation.py`; existing executor and compatibility tests were updated.
- Some applications are limited on small or low-variance datasets; warnings are surfaced rather than hidden. Text theme discovery remains exploratory.
- No application result has been validated on owner-approved real datasets, and no live Groq call has been made. Historical Olist metrics are not validation of this catalogue.
