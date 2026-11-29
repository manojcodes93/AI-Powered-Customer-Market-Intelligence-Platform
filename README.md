# MarketMind

MarketMind is a local, domain-aware data intelligence platform for the approved Olist Brazilian E-Commerce dataset, with a documentation-first banking adapter for future real anonymized transaction data.

The application follows the approved sequence:

`Raw CSV → validation → profile → EDA → cleaning → feature engineering → model training/evaluation → grounded interpretation → dashboard`

It uses a rule-based task recommender only. There is no AutoML system, no autonomous agent layer, no orchestration framework, no cloud dependency, and no external model provider configured.

## Architecture

See `docs/ARCHITECTURE.md` for layer ownership and `docs/EXECUTION_FLOW.md` for the exact execution sequence.

Main packages:

- `src/core/`: profiling, registry, recommender, pipeline execution, artifacts, steps, and end-to-end orchestration.
- `src/data/`: generic CSV loading, validation, cleaning, and SQLite storage.
- `src/analysis/`: generic EDA and Plotly report summaries.
- `src/domains/ecommerce/`: Olist detection, cleaning rules, and feature definitions.
- `src/domains/banking/`: contract-only adapter; no banking ML execution.
- `src/features/`: reusable feature primitives.
- `src/models/`: segmentation, churn, forecasting, sentiment, and shared evaluation.
- `src/genai/`: strict artifact-grounded interpretation.
- `src/dashboard/`: Streamlit application.

## Setup

Requirements: Python 3.10+ and Git.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Use `.env.example` as a placeholder template only. Create a local `.env` only if an optional GenAI provider is later approved. Never commit real secrets, datasets, or artifacts.

## Data setup

The active MVP dataset is the Olist Brazilian E-Commerce dataset from the officially approved source:

`https://github.com/olist/work-at-olist-data/tree/master/datasets`

Place these eight CSV files in `data/raw/olist/`:

- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `product_category_name_translation.csv`

`olist_geolocation_dataset.csv` remains deferred. Raw and processed data are Git-ignored.

## Run the full workflow

```powershell
python -c "from src.core.application import run_full_workflow; run_full_workflow()"
```

This writes local artifacts under `artifacts/`, including EDA summaries, model metrics, held-out predictions, segment summaries, and grounded interpretations.

## Run the dashboard

```powershell
streamlit run src/dashboard/app.py
```

The dashboard supports upload → profile → recommend → approve → run → results. It requires explicit approval before running the selected preparation pipeline or model task. Result tables show a 1,000-row preview; full outputs remain in `artifacts/`.

## Run tests

```powershell
python -m pytest -q
```

Current result after audit remediation, real-data validation, and the dashboard preview fix: `131 passed, 1 warning`. The warning comes from the external `anyio` pytest plugin.

## Validated Olist results

These results were measured on the eight approved Olist CSV files after audit remediation. Raw Olist data: 99,441 orders and customers, 112,650 order items, 99,224 reviews, order dates from `2016-09-04` to `2018-10-17`. Valid purchase rules leave 98,207 orders across 94,990 customers; 96.96% of those customers have one valid order.

- **Segmentation:** KMeans, 3 clusters, silhouette `0.7192`. Cluster sizes: `2,856 / 89,102 / 3,025`. The large cluster is predominantly one-order, low-value customers; the small high-value cluster averages about R$1,002 per customer; the repeat cluster averages 2.11 orders.
- **Churn:** Logistic regression; non-overlapping 180-day snapshot validation; ROC-AUC `0.5809`, PR-AUC `0.9897`, positive-rate/no-skill PR baseline `0.9871`, F1 `0.7730`, accuracy `0.6324`, precision `0.9897`, recall `0.6342`. The always-positive baseline gives accuracy `0.9871` and F1 `0.9935`, so this is not a strong practical churn model; PR-AUC is only `0.0026` above the prevalence baseline. Do not quote the historical `0.9900` as a meaningful validated score.
- **Forecasting:** Scaled Ridge, one-day horizon, chronological date-boundary split; MAE `5471.07`, RMSE `6757.47`, MAPE `46.92%` on 141 nonzero test rows with 4 zero rows excluded. Lag-1 persistence: MAE `6288.12`, RMSE `8064.85`, MAPE `24.82%`. Ridge improves absolute error but is materially worse on relative error, especially in the lowest revenue quartile.
- **Review sentiment:** TF-IDF + LogisticRegression on deduplicated review text; 5,952 duplicate rows removed; F1 `0.9063`, ROC-AUC `0.9470`, PR-AUC `0.9618`, positive-rate baseline `0.6144`, accuracy `0.8890`. Labels are rating-derived positive-review labels, not independently validated sentiment.

Business interpretation, baselines, leakage checks, and data-quality limitations are documented in `docs/DEVELOPMENT_LOG.md`, `docs/MILESTONES.md`, and `docs/DOMAIN_ADAPTERS.md`.

## Historical results

The pre-audit Olist results were generated with overlapping churn windows, unbaselined PR-AUC, incorrect average order value, incomplete forecasting row accounting, and possible duplicate review text. They are superseded and must not be quoted as final validated results.

## Governance

`AGENTS.md` is the controlling project document. Commits and pushes occur only at major checkpoints after explicit owner confirmation. The last pushed checkpoint is `0ae60bd`; real-data validation, dashboard preview fix, and documentation updates await the next explicit Git checkpoint.
