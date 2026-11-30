# MarketMind Test Dataset Policy

> **Status:** Real-data integration validation remains pending. Locally generated synthetic datasets were explicitly approved by the project owner on 2026-11-30 for pipeline and approval-gate validation only. They are not real-world model performance evidence.

## 1. Core policy

- Integration validation with real data requires multiple structurally different real datasets supplied by the owner or explicitly approved before acquisition.
- The real-data set must include datasets with and without target labels.
- CSV and XLSX ingestion must both be represented.
- Datasets and artifacts must remain local and Git-ignored.
- Private or sensitive records must not be committed.
- Synthetic datasets generated under the 2026-11-30 exception must not be used to claim model accuracy, business truth, or production readiness.
- Every dataset needs a source note, approval status, structural summary, and intended validation purpose.
- Test results and metrics must be reported only after actual execution.

## 2. Approved synthetic integration-validation exception

The project owner explicitly approved local synthetic datasets for this milestone. No dataset was downloaded and no external resource was used. The generator is `src/data/synthetic.py`; the runner is `scripts/generate_synthetic_datasets.py`. Generated files live in `data/integration/` and reports in `artifacts/integration_validation/`, both ignored by Git.

Run the generator and validator with:

```bash
python scripts/generate_synthetic_datasets.py --rows 300
```

The generator creates clean and problematic variants of six scenarios in both CSV and XLSX: 24 local files per run. Seeds are fixed so results are reproducible.

| Scenario | Target status | Structural traits | Validation purpose |
|---|---|---|---|
| `ecommerce_transactions` | Categorical `order_status` | Order ids, customer ids, dates, categories, quantities, prices, derived total | Classification, regression, forecasting, trends, correlations, outliers |
| `customer_retention` | Binary `churn_label` | Tenure, charges, tickets, contract, service tier, signup date | Churn, binary classification, imbalanced-target behavior |
| `employee_attrition` | Binary `attrition_label` | Department, job level, salary, overtime, satisfaction | Binary classification and feature-gate validation |
| `sales_time_series` | Numeric `revenue` | Daily dates, product line, region, units, price, discount | Forecasting with time-based split, trends, regression |
| `product_reviews` | Label `rating` plus text | Review ids, dates, reviewer names, review text, helpful votes | Sentiment, text classification, text theme discovery |
| `general_tabular` | No declared target | Numeric values, categorical code, boolean flag, notes text | Profiling, segmentation, anomaly detection, unsupervised text discovery |

Problematic variants inject whitespace, blank strings, missing values, duplicate rows, mixed numeric values, invalid dates, high-cardinality text, constant columns, imbalanced labels, and missing/duplicate review text. Dedicated edge-case fixtures also cover duplicate raw headers, multi-sheet XLSX, empty files, very small datasets, and large datasets.

## 3. Real-data classes still required

| Class | Target status | Purpose | Current status |
|---|---|---|---|
| Labeled tabular classification | With target | Classification contract and baseline behavior. | Pending owner supply/approval. |
| Labeled tabular regression | With target | Regression contract and baseline validation. | Pending owner supply/approval. |
| Unlabeled tabular | Without target | Profiling, cleaning, EDA, segmentation, anomaly detection. | Pending owner supply/approval. |
| Time-indexed numeric | With or without target | Trend analysis and forecasting time-split validation. | Pending owner supply/approval. |
| Labeled text | With label | Sentiment and text classification contracts. | Pending owner supply/approval. |
| Unlabeled text | Without label | Exploratory text theme discovery. | Pending owner supply/approval. |
| Messy real table | Any | Quality assessment and safe/destructive cleaning policy. | Pending owner supply/approval. |
| XLSX dataset | Any | Approved XLSX ingestion using `openpyxl`. | Pending owner supply/approval. |

## 4. Structural difference criteria

Real datasets should differ in at least several of these dimensions:

- File format: CSV vs XLSX.
- Presence/absence of target labels.
- Target type: categorical, numeric, datetime-driven, or none.
- Column roles: numeric, categorical, text, datetime, identifier-heavy.
- Missingness patterns.
- Cardinality and class balance.
- Number of rows and columns.
- Time coverage and grain.
- Duplicate or near-duplicate records.
- Sensitive-data considerations.

## 5. Approval record template

For each approved real dataset, record:

```text
Dataset name / class:
Owner or source:
Approval decision and date:
Local path under data/integration/:
File format:
Structural summary:
Target/features confirmed by owner:
Intended milestones/applications:
Privacy or redistribution notes:
Known limitations:
```

Do not record secrets or private identifiers in documentation.

## 6. Status

Synthetic pipeline validation is implemented and executed. Real-data validation remains pending. No real-world performance claim is made from generated datasets, and Olist results remain historical evidence for the optional legacy example only.
