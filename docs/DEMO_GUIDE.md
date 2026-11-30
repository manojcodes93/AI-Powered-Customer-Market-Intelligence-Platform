# MarketMind Demo Guide

This guide walks through a real demonstration using the approved Olist dataset. Run all commands from the repository root.

## Preparation

1. Confirm the eight approved CSV files are in `data/raw/olist/`:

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

2. Install dependencies and verify tests:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

Expected result: `133 passed, 1 warning`.

## 1. Launch MarketMind

```powershell
streamlit run src/dashboard/app.py
```

The dashboard opens with a sidebar for data intake and four tabs: Overview, Tasks, Results, and Artifacts.

## 2. Upload the Olist dataset

In the sidebar, upload all eight CSV files with their exact filenames.

Point out:

- Upload is limited to eight CSV files and 50 MB per file.
- Duplicate filenames, malformed CSVs, and structurally invalid tables are rejected.
- The sidebar shows the number of validated tables and executable tasks.

## 3. Inspect the dataset profile

Open the **Overview** tab.

Show:

- Tables loaded: `8`.
- Executable tasks: typically `4` for a complete Olist upload.
- Union profile JSON in the expander.

Explain that this is a union profile across uploaded tables and does not preserve column-level table provenance.

## 4. Review recommended tasks

Open the **Tasks** tab.

Show the executable candidates:

- Churn — confidence 95%, time-based validation.
- Review Sentiment — confidence 90%, random split with deduplication.
- Segmentation — confidence 85%, unsupervised.
- Forecasting — confidence 80%, time-based validation.

Point out that recommendations use union columns, while execution still requires the approved Olist table filenames.

## 5. Approve and execute workflows

In the sidebar:

1. Tick the approval checkbox.
2. Optionally run **Run approved preparation pipeline** to show generic profile, EDA, and cleaning counts.
3. Select a task from the task selectbox.
4. Click **Run selected task**.

Explain that approval is enforced again in the domain execution layer, so unapproved execution is blocked even if UI state is bypassed.

## 6. Explore the four result views

### Segmentation

Select **Segmentation** and run.

Show:

- Silhouette card: `0.7192`.
- Cluster sizes: `2,856 / 89,102 / 3,025`.
- Cluster summary preview.

Say: the large cluster is mostly one-order low-value customers; the small clusters are repeat and high-value hypotheses, not validated business labels.

### Churn

Select **Churn** and run.

Show:

- ROC-AUC `0.5809`, PR-AUC `0.9897`, F1 `0.7730`.
- Grounded interpretation.
- Saved artifact paths.

Say: the positive rate baseline is `0.9871`, so the high PR-AUC is mostly prevalence. The model is conservative and not suitable for broad retention targeting. Do not quote the historical `0.9900` as a meaningful result.

### Forecasting

Select **Forecasting** and run.

Show:

- Model MAE `5471.07`, RMSE `6757.47`, MAPE `46.92%`.
- Lag-1 baseline MAE `6288.12`, RMSE `8064.85`, MAPE `24.82%`.

Say: Ridge improves absolute error but loses on relative error, especially on low-revenue days. The split is chronological with a one-day horizon.

### Review Sentiment

Select **Review Sentiment** and run.

Show:

- F1 `0.9063`, ROC-AUC `0.9470`, PR-AUC `0.9618`.
- Positive-rate baseline `0.6144`.

Say: labels are rating-derived positive-review labels, not independently validated sentiment. Exact duplicate reviews were removed before splitting.

## 7. View reports and GenAI interpretations

Open the **Artifacts** tab.

Show:

- `*/metrics.json`
- `*/interpretation.json`

Explain:

- Full predictions and cluster summaries remain under `artifacts/<task>/`.
- Dashboard result tables are capped at 1,000 rows to remain responsive.
- Interpretations are generated only from saved artifacts; no external LLM provider is configured.

## 8. Full workflow command demo

For a scripted demonstration outside the UI:

```powershell
python -c "from src.core.application import run_full_workflow; run_full_workflow()"
```

Expected artifact directories:

```text
artifacts/eda/
artifacts/segmentation/
artifacts/churn/
artifacts/forecasting/
artifacts/review_sentiment/
```

## Troubleshooting

| Symptom | Explanation |
|---|---|
| No executable tasks | Uploaded columns do not match an approved task contract. |
| Missing required tables at execution | Filenames do not match approved Olist stems. |
| Upload rejected | Too many files, duplicate name, parse error, or structural validation failure. |
| Results tab empty | Run an approved task first. |
| Artifact display warning | Saved JSON artifact is missing or unreadable. |
| Large preview caption | Result table exceeded the 1,000-row preview cap; full output is in artifacts. |
