# MarketMind Test Dataset Policy

> **Status:** Dataset acquisition and integration validation are pending owner supply or explicit owner approval. No dataset is assumed available, and no integration result is claimed here.

MarketMind must be validated on multiple structurally different **real** datasets. These datasets must be supplied by the owner or explicitly approved before acquisition. No external dataset may be downloaded silently.

## 1. Core policy

- Integration validation requires multiple structurally different real datasets.
- The set must include datasets with target labels and datasets without target labels.
- CSV and XLSX ingestion must both be represented where feasible.
- Datasets must remain local and Git-ignored.
- Private or sensitive records must not be committed.
- No fake or synthetic dataset may be used for model execution or integration validation.
- Small synthetic DataFrames are allowed only for isolated unit tests of pure mechanics and must never be used to claim model performance.
- Every dataset needs a source note, approval status, structural summary, and intended validation purpose.
- Test results and metrics must be reported only after actual execution.

## 2. Required dataset classes

| Class | Target status | Purpose | Key structural traits | Current status |
|---|---|---|---|---|
| Labeled tabular classification | With target | Classification and churn-like contract validation; imbalanced baseline behavior. | Categorical target, mixed numeric/categorical features, adequate label coverage. | Pending owner supply/approval. |
| Labeled tabular regression | With target | Regression contract and baseline validation. | Numeric target, mixed features, finite values. | Pending owner supply/approval. |
| Unlabeled tabular | Without target | Profiling, quality, safe cleaning, EDA, segmentation, anomaly detection. | Numeric/categorical columns, no required label. | Pending owner supply/approval. |
| Time-indexed numeric | With or without target | Trend analysis and forecasting time-split validation. | Confirmed datetime, numeric measure, regular or documented irregular time grain. | Pending owner supply/approval. |
| Labeled text | With label | Sentiment and text classification contracts. | Text column plus confirmed label; label provenance documented. | Pending owner supply/approval. |
| Unlabeled text | Without label | Text theme discovery as exploratory only. | Text column with adequate coverage. | Pending owner supply/approval. |
| Messy real table | Any | Quality assessment and safe/destructive cleaning policy. | Missing values, blank strings, whitespace, ambiguous types, empty rows/columns. | Pending owner supply/approval. |
| XLSX dataset | Any | Approved XLSX ingestion path using `openpyxl`. | Workbook sheet with headers and real records. | Pending owner supply/approval. |

## 3. Structural difference criteria

Datasets should differ in at least several of these dimensions:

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

## 4. Approval record template

For each approved dataset, record:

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

## 5. Status

No real dataset is currently declared approved for revised-scope integration validation in these documents. The owner has not supplied or explicitly approved structurally different real datasets for this purpose. Current tests use small synthetic DataFrames only to verify isolated mechanics such as ingestion, cleaning, scoring, and executor gates; they are not model performance evidence and do not satisfy integration validation.

Olist remains an optional historical example under `docs/DOMAIN_ADAPTERS.md` and `docs/VALIDATION_RESULTS.md`; its prior results do not satisfy the dataset-agnostic integration requirement.

Generic platform integration validation status: **pending owner-supplied or explicitly approved datasets**. No real-dataset demo, cross-dataset comparison, or model-performance claim is made.
