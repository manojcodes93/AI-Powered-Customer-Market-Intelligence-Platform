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

Create a local `.env` only if an optional GenAI provider is later approved. Never commit `.env`, datasets, or artifacts.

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

The dashboard supports upload → profile → recommend → approve → run → results. It requires explicit approval before running the selected preparation pipeline or model task.

## Run tests

```powershell
python -m pytest -q
```

Current result: `121 passed, 1 warning`. The warning comes from the external `anyio` pytest plugin.

## Model summary

Actual Olist integration metrics from the completed local run:

- Segmentation: KMeans on standardized RFM features; silhouette `0.7191`.
- Churn: class-weighted logistic regression with snapshot-based validation; ROC-AUC `0.5771`, PR-AUC `0.9900`, F1 `0.8524`.
- Forecasting: Ridge with chronological validation; model MAE `5470.36`, RMSE `6755.48`, MAPE `46.89%`; compared with lag-1 persistence baseline MAE `6288.12`, RMSE `8064.85`, MAPE `24.82%`.
- Review sentiment: TF-IDF unigrams/bigrams plus logistic regression; F1 `0.9134`, ROC-AUC `0.9460`.

These results are local outputs, not committed artifacts. See `docs/MILESTONES.md` and `docs/DEVELOPMENT_LOG.md` for limitations.

## Governance

`AGENTS.md` is the controlling project document. Commits and pushes occur only at major checkpoints after explicit owner confirmation. At the current checkpoint, Milestones 9–17 are implemented and tested locally but are not yet committed or pushed.
