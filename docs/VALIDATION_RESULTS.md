# MarketMind Validation Results

> [!WARNING]
> **HISTORICAL-ONLY SECTION BELOW.** The dataset inventory and measured-model results under “Historical dataset inventory and results” belong to the optional legacy Olist example from the superseded Olist-deep + banking-ready MVP. They are preserved for historical and regression context only and are **not validation results for the dataset-agnostic MarketMind platform** approved on 2026-11-30. Current synthetic/mocked verification sections are explicitly labeled. Do not present historical Olist metrics as current platform performance. See `docs/DEVELOPMENT_LOG.md` for the pivot and `docs/TEST_DATASETS.md` for the pending real-dataset validation policy.

## Current milestone verification — Application Intelligence and Analytical Quality Improvement

Verification for the current workstream was run locally with synthetic data and mocked/fallback GenAI paths only.

- `python -m pytest -q`: **304 passed, 7 warnings**. The warnings are the external `anyio` `CallSpec2` deprecation and scikit-learn convergence warnings from tiny synthetic text-cluster tests.
- `python -m pytest -q tests/test_core_integration.py tests/test_integration_edge_cases.py tests/test_integration_safety.py`: **26 passed, 1 warning**.
- `python scripts/generate_synthetic_datasets.py`: **24 datasets generated, 24 validated, 0 issues**.
- The current script run is not evidence of real-world model performance; no live Groq call was made and no real dataset was used.
- No Git commit or push was made for this work.

## Synthetic integration validation — completed 2026-11-30

The project owner explicitly approved locally generated synthetic datasets for pipeline and approval-gate validation. The validated run generated 24 local files: six structurally different scenarios, clean and problematic variants, in CSV and XLSX. Each dataset was run through ingestion, validation, schema and role inference, quality assessment, safe cleaning, destructive-approval reporting, EDA, deterministic findings, role confirmation, all 16 compatibility results, all 16 executor entries, deterministic fallback interpretation, and CSV/JSON/HTML exports.

Earlier synthetic run result recorded at that milestone:

- Datasets generated: `24`.
- Datasets validated: `24`.
- Application execution records: `384`.
- Reported issues: `0`.
- Live Groq calls: `0`.
- Full pytest suite after implementation: `259 passed, 1 warning`.

These results validate workflow mechanics, gates, exports, and failure handling. They are not real-world model performance evidence. Real-data integration validation remains pending owner-supplied or explicitly approved datasets.

## Generic platform validation status — real data pending

The dataset-agnostic MarketMind platform has not been validated on owner-supplied or explicitly approved real datasets. No structurally different real datasets were supplied, so no real-dataset performance result is claimed here.

The historical Olist results below belong to the superseded optional example and must not be read as validation of the generic platform.

## Historical dataset inventory and results

This section records the actual results measured after audit remediation on the eight approved Olist CSV files. Raw data was present locally under `data/raw/olist/`; nothing was downloaded and no synthetic data was used.

### Dataset inventory

| Table | Rows | Columns |
|---|---:|---:|
| `olist_customers_dataset.csv` | 99,441 | 5 |
| `olist_orders_dataset.csv` | 99,441 | 8 |
| `olist_order_items_dataset.csv` | 112,650 | 7 |
| `olist_order_payments_dataset.csv` | 103,886 | 5 |
| `olist_order_reviews_dataset.csv` | 99,224 | 7 |
| `olist_products_dataset.csv` | 32,951 | 9 |
| `olist_sellers_dataset.csv` | 3,095 | 4 |
| `product_category_name_translation.csv` | 71 | 2 |

Order dates span `2016-09-04 21:15:19` to `2018-10-17 17:30:18`. Valid purchase rules exclude `canceled` and `unavailable`, leaving 98,207 valid orders across 94,990 customers. 92,102 valid customers (96.96%) have exactly one valid order. 58,247 reviews have no comment text.

### Actual results

| Task | Algorithm | Actual measured metrics | Baseline |
|---|---|---|---|
| Segmentation | KMeans on standardized RFM | Silhouette `0.7192`; clusters `2,856 / 89,102 / 3,025` | No ground-truth labels |
| Churn | Class-weighted logistic regression | ROC-AUC `0.5809`; PR-AUC `0.9897`; F1 `0.7730`; accuracy `0.6324`; precision `0.9897`; recall `0.6342` | Positive rate / no-skill PR-AUC `0.9871`; always-positive accuracy `0.9871`, F1 `0.9935` |
| Forecasting | Scaled Ridge regression | MAE `5471.07`; RMSE `6757.47`; MAPE `46.92%` | Lag-1 persistence MAE `6288.12`; RMSE `8064.85`; MAPE `24.82%` |
| Review sentiment | TF-IDF + logistic regression | F1 `0.9063`; ROC-AUC `0.9470`; PR-AUC `0.9618`; accuracy `0.8890`; precision `0.9412`; recall `0.8740` | Positive-rate baseline `0.6144` |

### Customer segmentation

#### Methodology

Features are recency, frequency, monetary value, and average order value from valid orders. KMeans is used because it is an approved unsupervised clustering algorithm suitable for behavioral grouping. The workflow reports silhouette and cluster sizes; no ground-truth segment labels exist.

#### Measured profile

| Cluster | Customers | Recency days | Orders | Monetary value | Average order value |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,856 | 226.26 | 2.11 | R$241.55 | R$114.05 |
| 1 | 89,102 | 243.27 | 1.00 | R$109.69 | R$109.69 |
| 2 | 3,025 | 253.24 | 1.01 | R$1,002.10 | R$991.74 |

#### Interpretation

The clusters are structurally distinct but not business-validated. The large cluster represents mostly one-order, low-value behavior. The small high-value cluster is useful for campaign hypotheses; the repeat cluster is small but behaviorally different. Silhouette shows separation, not profitability, retention, or causality.

### Churn prediction

#### Methodology

The approved churn definition uses `customer_unique_id`, a 180-day observation window, and a 180-day prediction window. Canceled and unavailable orders are excluded. Features use only information available before the prediction window. Snapshots are spaced by at least the 180-day prediction horizon, and the implementation rejects training label windows that extend into the test period.

Training snapshots: `2017-03-12` and `2017-09-08`. Test snapshot: `2018-03-07`. Training rows: `23,175`; test rows: `35,338`.

#### Measured confusion matrix

|  | Predicted active | Predicted churn |
|---|---:|---:|
| Actually active | 224 | 231 |
| Actually churn | 12,760 | 22,123 |

#### Baseline comparison

The test positive rate is `0.9871`. An always-positive classifier gets accuracy `0.9871` and F1 `0.9935`. The measured PR-AUC is only `0.0026` above the prevalence baseline, and ROC-AUC `0.5809` indicates weak ranking quality.

The model is conservative: when it predicts churn it is usually right, but it misses about 36.6% of actually inactive customers. Its practical value is limited to a small high-confidence retention shortlist, not broad churn prediction.

#### Leakage and data-quality checks

- 374 customers appear in both train and test snapshots, covering 1.06% of test rows.
- Re-scoring the 98.94% novel-customer test rows gives F1 `0.7728`, so overlap is not materially inflating the result.
- The dominant issue is label imbalance caused by 96.96% of valid customers having one purchase.
- Competitor purchases are unobservable, Olist has no contractual churn field, and recent customers near dataset end may not be labelable.

The historical churn PR-AUC `0.9900` was a prevalence artifact and is superseded.

### Sales forecasting

#### Methodology

Daily revenue is built from valid order item prices, with missing dates filled as zero. Features are past-only `lag_1`, `lag_7`, `rolling_mean_7`, and calendar fields. Scaled Ridge regression predicts next-day revenue. The horizon is one day. The split is chronological by date boundary: 578 training days through `2018-04-11`, then 145 test days from `2018-04-12` to `2018-09-03`. No random split is used.

MAE and RMSE use all 145 test rows. MAPE uses 141 nonzero rows; 4 zero-revenue rows are excluded from MAPE only.

#### Baseline comparison

| Metric | Ridge model | Lag-1 persistence | Lag-7 diagnostic |
|---|---:|---:|---:|
| MAE | 5471.07 | 6288.12 | 8151.23 |
| RMSE | 6757.47 | 8064.85 | 10573.59 |
| MAPE | 46.92% | 24.82% | 72.59% |

Ridge improves MAE by about 13.0% and RMSE by about 16.2% versus lag-1 persistence, but MAPE is about 22.1 percentage points worse. MAPE by actual-revenue quartile:

| Quartile | Ridge MAPE | Persistence MAPE |
|---|---:|---:|
| Q1 lowest revenue | 141.04% | 40.05% |
| Q2 | 15.19% | 20.46% |
| Q3 | 13.52% | 21.17% |
| Q4 highest revenue | 15.24% | 17.18% |

Overall bias is small (mean error `+118.85`), but individual spike days have large errors. The model is better for absolute daily revenue error and typical mid/high-volume days, but unreliable for percentage planning on quiet days.

#### Leakage and data-quality concerns

- All lag and rolling features are computed from earlier dates only.
- The split is strictly chronological.
- Zero-revenue days are retained for MAE/RMSE and excluded only from MAPE with explicit row accounting.
- The test window is short, and no external demand drivers are included.

### Review sentiment analysis

#### Methodology

The label is rating-derived positive-review classification: `review_score >= 4` is positive. Reviews are stripped of accents, lowercased, and represented with TF-IDF unigrams and bigrams. Logistic regression is the classifier. Normalized exact duplicates are removed before a stratified random split. This is not independently validated sentiment annotation.

Deduplication removed 5,952 rows. Training rows: `27,998`; test rows: `7,000`. Train positive rate: `0.6145`; test positive rate: `0.6144`.

#### Baseline comparison

The always-positive baseline accuracy is `0.6144`. The model reaches accuracy `0.8890` and F1 `0.9063`, with PR-AUC `0.9618` against a `0.6144` baseline.

#### Interpretation and concerns

The model is strong for triaging rating-derived positive versus negative review text. It does not prove independently validated sentiment understanding. Exact normalized deduplication does not remove near-duplicates, random splitting does not test temporal drift, and 58,247 reviews without text are excluded.

### GenAI interpretation

No external provider or API key was configured. Interpretations use the deterministic artifact-only fallback, preserve `provider_used: false`, and quote only saved metrics and artifact paths. They are not a new source of results.

### Reproduction

Run from the repository root:

```powershell
python -c "from src.domains.ecommerce.legacy_application import run_full_workflow; run_full_workflow()"
python -m pytest -q
```

Metrics and predictions are written under `artifacts/<task>/`. The UI was also verified with Streamlit `AppTest` against real Olist uploads; committed tests cover workflow helpers, approval enforcement, preview limits, and display helpers.

### Historical results

Pre-audit results were generated with overlapping churn windows, unbaselined PR-AUC, incorrect average order value, incomplete forecast row accounting, and possible duplicate review text. They are superseded and must not be quoted as final validated performance.
