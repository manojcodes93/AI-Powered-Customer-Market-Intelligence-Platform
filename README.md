# MarketMind

MarketMind is a local, domain-aware data intelligence platform that turns approved CSV datasets into reproducible profiles, task recommendations, model results, and grounded interpretations. The current MVP is deliberately focused on the Olist Brazilian e-commerce dataset, while the banking domain is represented by a documented adapter contract with execution disabled.

This project emphasizes controlled workflows: no AutoML, no silent dataset generation, no unapproved external services, and no invented interpretation. Every result shown in the dashboard or written to `artifacts/` comes from an executed local pipeline.

## 1. Problem statement

Business teams often jump from raw tables straight to models, skipping validation, profiling, leakage-aware feature design, baseline comparison, and result grounding. That produces impressive-looking demos that are hard to trust or explain.

MarketMind addresses this by providing a transparent path:

```text
raw data → validation → profiling → domain detection → approved execution → evaluation → grounded interpretation
```

The platform is designed for demonstration and interview discussion, not as a production SaaS system.

## 2. Key features

- Domain-independent ingestion, profiling, validation, cleaning, SQLite storage, registries, and pipeline execution in `src/core/` and `src/data/`.
- Olist-specific rules isolated in `src/domains/ecommerce/`; banking remains contract-only in `src/domains/banking/`.
- Rule-based task recommender with executable-task filtering.
- Four approved ML workflows: customer segmentation, churn prediction, daily sales forecasting, and review sentiment classification.
- Time-based evaluation for churn and forecasting.
- PR-AUC prevalence baselines, forecast zero-row accounting, and explicit split metadata.
- Artifact-only GenAI interpretation with a deterministic fallback; no provider or API key is required.
- Streamlit dashboard with upload validation, explicit approval gate, tabs, metric cards, result previews, and artifact discovery.
- Local-only data and artifacts; no datasets, credentials, or generated outputs are tracked in Git.

## 3. Technical architecture

MarketMind uses a layered Python architecture with domain adapters:

```text
CSV files / Streamlit uploads
        ↓
src/data/loader.py + validator.py
        ↓
src/core/profiling.py + registry.py + recommender.py + pipeline.py
        ↓
src/analysis/eda.py + reports.py
        ↓
src/domains/ecommerce/cleaning.py + features.py
        ↓
src/features/builders.py
        ↓
src/models/*
        ↓
artifacts/* (metrics, predictions, reports, interpretations)
        ↓
src/genai/interpreter.py + src/dashboard/app.py
```

Ownership rules:

- Generic modules do not contain Olist or banking business rules.
- Domain adapters own detection, task recommendations, feature definitions, and evaluation contracts.
- Model modules own training and evaluation only for approved tasks.
- GenAI may summarize saved artifacts only.
- The dashboard calls approved modules and contains no business logic.

See `docs/ARCHITECTURE.md` for the diagram and module responsibilities.

## 4. Technology stack

Validated environment: Python `3.13.13`, pandas `3.0.3`, NumPy `2.4.6`, scikit-learn `1.8.0`, Plotly `7.2.0`, Streamlit `1.60.0`, pytest `9.2.0`, SQLite via Python standard library.

Declared minimum dependencies in `requirements.txt`:

- pandas, NumPy, scikit-learn
- Plotly, Streamlit
- pytest
- SQLite from the Python standard library
- python-dotenv is retained as an approved optional configuration helper, but current GenAI interpretation does not read environment variables

No PostgreSQL, Docker, Kubernetes, cloud services, orchestration framework, AutoML system, or external LLM provider is used in the demonstrable MVP.

## 5. Project directory structure

```text
market-mind/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .env.example
├── src/
│   ├── core/
│   │   ├── application.py
│   │   ├── artifacts.py
│   │   ├── pipeline.py
│   │   ├── profiling.py
│   │   ├── recommender.py
│   │   ├── registry.py
│   │   └── steps.py
│   ├── data/
│   │   ├── cleaner.py
│   │   ├── loader.py
│   │   ├── storage.py
│   │   └── validator.py
│   ├── analysis/
│   │   ├── eda.py
│   │   └── reports.py
│   ├── domains/
│   │   ├── base.py
│   │   ├── ecommerce/
│   │   │   ├── adapter.py
│   │   │   ├── cleaning.py
│   │   │   ├── features.py
│   │   │   └── tasks.py
│   │   └── banking/
│   │       └── adapter.py
│   ├── features/
│   │   └── builders.py
│   ├── genai/
│   │   ├── interpreter.py
│   │   └── prompts.py
│   ├── models/
│   │   ├── churn.py
│   │   ├── evaluation.py
│   │   ├── forecasting.py
│   │   ├── nlp.py
│   │   └── segmentation.py
│   └── dashboard/
│       ├── app.py
│       └── workflow.py
├── tests/
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEMO_GUIDE.md
│   ├── DEVELOPMENT_LOG.md
│   ├── DOMAIN_ADAPTERS.md
│   ├── EXECUTION_FLOW.md
│   ├── MILESTONES.md
│   ├── PORTFOLIO.md
│   └── VALIDATION_RESULTS.md
├── data/raw/olist/          # local only, Git-ignored
├── data/processed/          # local only, Git-ignored
└── artifacts/               # local only, Git-ignored
```

## 6. Complete application workflow

### Dashboard workflow

```text
upload CSVs → validate structure → profile union of columns → detect domain
→ recommend executable tasks → approve → run preparation or selected task
→ display metrics and interpretation → save artifacts
```

The dashboard enforces upload limits, duplicate-filename rejection, parse/validation errors, explicit execution approval, 1,000-row result previews, and guarded artifact display.

### Full local workflow

```text
load eight Olist CSVs → clean via Olist rules → profile cleaned tables
→ recommend tasks → generate EDA artifacts → run four models
→ save metrics/predictions → generate grounded interpretations
```

Run this from the repository root:

```powershell
python -c "from src.core.application import run_full_workflow; run_full_workflow()"
```

Dashboard uploads are validated with `src/data/validator.py`; the full local workflow assumes the approved files are already present and applies domain cleaning before profiling.

## 7. ML models and algorithms used

| Task | Algorithm | Target / output | Validation | Key features |
|---|---|---|---|---|
| Segmentation | KMeans | Three behavioral customer clusters | Unsupervised; silhouette only | RFM: recency, frequency, monetary value, average order value |
| Churn | Class-weighted logistic regression | Inactivity churn for `customer_unique_id` | 180-day snapshot panels; two train snapshots, one test snapshot; no overlapping label windows | RFM plus tenure, observed only before the prediction window |
| Forecasting | Scaled Ridge regression | Next-day daily revenue | Chronological date-boundary split; one-day horizon | Past lags, rolling mean, calendar features |
| Review sentiment | TF-IDF + logistic regression | Rating-derived positive review label (`review_score >= 4`) | Stratified random split after normalized-text deduplication | Portuguese review text, accents stripped, unigrams and bigrams |

Churn uses the approved definition: 180-day observation window, 180-day prediction window, canceled and unavailable orders excluded, and no competitor purchases observable.

## 8. Actual evaluation results

Measured after audit remediation on the approved local Olist files. No synthetic data was used.

| Task | Actual measured result | Appropriate baseline | Interpretation |
|---|---|---|---|
| Segmentation | Silhouette `0.7192`; clusters `2,856 / 89,102 / 3,025` | No ground truth | Strong structural separation, but not business truth |
| Churn | ROC-AUC `0.5809`, PR-AUC `0.9897`, F1 `0.7730`, accuracy `0.6324`, precision `0.9897`, recall `0.6342` | Positive rate / no-skill PR-AUC `0.9871`; always-positive accuracy `0.9871`, F1 `0.9935` | PR-AUC is only `0.0026` above baseline; weak practical ranking, useful only as a high-confidence shortlist |
| Forecasting | MAE `5471.07`, RMSE `6757.47`, MAPE `46.92%` | Lag-1 persistence MAE `6288.12`, RMSE `8064.85`, MAPE `24.82%` | Ridge improves absolute error but is materially worse on relative error |
| Review sentiment | F1 `0.9063`, ROC-AUC `0.9470`, PR-AUC `0.9618`, accuracy `0.8890` | Positive-rate baseline `0.6144` | Strong rating-derived review classification, not independently validated sentiment |

Forecast MAE and RMSE use all 145 test rows. MAPE uses 141 nonzero rows; 4 zero-revenue rows are excluded from MAPE only. Churn train/test customer overlap is 374 customers (`1.06%` of test rows); a novel-customer subset gives F1 `0.7728`.

Historical pre-audit metrics, including churn PR-AUC `0.9900`, are superseded and must not be quoted as meaningful validated performance. See `docs/VALIDATION_RESULTS.md` for methodology, diagnostics, and limitations.

## 9. Dataset information and attribution

Source: Olist Brazilian E-Commerce dataset from the approved repository:

`https://github.com/olist/work-at-olist-data/tree/master/datasets`

Required files in `data/raw/olist/`:

```text
olist_customers_dataset.csv
olist_orders_dataset.csv
olist_order_items_dataset.csv
olist_order_payments_dataset.csv
olist_order_reviews_dataset.csv
olist_products_dataset.csv
olist_sellers_dataset.csv
product_category_name_translation.csv
```

Use the exact filenames because dashboard task execution keys tables by file stem. `olist_geolocation_dataset.csv` is intentionally deferred.

Validated row counts: customers `99,441`, orders `99,441`, order items `112,650`, payments `103,886`, reviews `99,224`, products `32,951`, sellers `3,095`, category translations `71`. Order dates span `2016-09-04` to `2018-10-17`.

The dataset is local-only and Git-ignored. Review upstream license and attribution terms before redistributing it.

## 10. Installation and setup

Run all commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

Current suite result: `133 passed, 1 warning`. The warning comes from the external `anyio` pytest plugin.

Place the eight approved Olist CSV files in `data/raw/olist/`. Do not commit them. `.env` is not required; `.env.example` only documents placeholders for a possible future approved GenAI provider and is not currently read by the application.

## 11. How to run the application

Full local workflow:

```powershell
python -c "from src.core.application import run_full_workflow; run_full_workflow()"
```

Streamlit dashboard:

```powershell
streamlit run src/dashboard/app.py
```

Generated files appear under:

```text
artifacts/eda/
artifacts/segmentation/
artifacts/churn/
artifacts/forecasting/
artifacts/review_sentiment/
```

See `docs/DEMO_GUIDE.md` for a guided demonstration.

## 12. Screenshot placeholders

Screenshots are not committed because this repository is text-first and the dashboard is local. Add real captures under `docs/assets/` when desired.

| Placeholder path | Intended capture |
|---|---|
| `docs/assets/dashboard-overview.png` | Sidebar upload, overview tab, and profile summary |
| `docs/assets/dashboard-recommendations.png` | Recommended executable tasks and approval checkbox |
| `docs/assets/dashboard-churn-results.png` | Churn metric cards, interpretation, and artifact paths |
| `docs/assets/dashboard-artifacts.png` | Saved metrics and interpretation artifacts |

Do not add fabricated screenshots or synthetic result panels.

## 13. Known limitations and future improvements

- Churn is inactivity-based, not contractual; competitor purchases are unobservable, and 96.96% of valid customers made one purchase.
- Forecasting is one-step daily revenue with no external demand drivers; relative error is poor on low-revenue days.
- Sentiment labels are rating-derived, not independently annotated sentiment; reviews without text are excluded.
- Bank adapter is documented only; no banking ML is executed.
- GenAI uses deterministic artifact-only fallback unless a provider is explicitly approved and implemented.
- Exact dashboard filename requirements are documented but not enforced by the recommender; missing-table errors appear at execution.
- Future work should focus on calibrated churn baselines, forecast error analysis, temporal sentiment validation, and optional provider integration only after owner approval.

## 14. Governance and portfolio aids

`AGENTS.md` is the controlling project document. Commits and pushes occur only at major checkpoints after explicit owner confirmation. Last pushed checkpoint: `665bba9` (`validated Olist workflows and kept dashboard responsive..`).

Portfolio and interview material:

- `docs/ARCHITECTURE.md`: system architecture and module map.
- `docs/EXECUTION_FLOW.md`: end-to-end flow diagrams.
- `docs/VALIDATION_RESULTS.md`: actual metrics, baselines, and diagnostics.
- `docs/DEMO_GUIDE.md`: practical showcase script.
- `docs/PORTFOLIO.md`: resume description, highlights, and interview preparation.
