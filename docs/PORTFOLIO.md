# MarketMind Portfolio Narrative

> **Status:** Implemented and validated end to end on owner-approved local synthetic datasets; not validated on real datasets. This narrative describes current code capabilities only. No dataset-agnostic model performance is claimed, and historical Olist metrics are not validation of this scope.

## Resume project description

**MarketMind — Dataset-Agnostic Data Intelligence Platform (Implemented; real-dataset validation pending)**

Built a local Python platform that accepts one CSV or XLSX dataset at a time, validates and profiles data quality, infers schema and semantic roles, applies safe automatic cleaning, generates EDA and deterministic findings, and supports grounded conversational exploration through optional non-agentic Groq integration. Implemented a predefined analytical/ML application catalogue with deterministic compatibility scoring, hard eligibility gates, explicit cleaning and execution approvals, scikit-learn-based execution, local artifacts, CSV/HTML/JSON exports, and a Streamlit dashboard with three product sections plus an assistant tab. The generic path is dataset-agnostic; Olist remains an optional historical example.

## Implemented highlights

1. **Dataset-agnostic architecture** — no required filenames, fixed schemas, domain columns, or Olist defaults in the generic workflow.
2. **Governed data preparation** — safe automatic cleaning, separately approved destructive cleaning, preserved originals, and computed before/after reports.
3. **Grounded intelligence** — deterministic findings and optional Groq explanations limited to sanitized computed context, with no raw rows by default.
4. **Predefined application catalogue** — 16 ids, Python-only compatibility scores, hard gates, status labels, explicit target/feature confirmation, and approval-gated execution.
5. **Evaluation discipline** — baselines, time-based forecasting validation, documented limitations, and no claims without actual test execution.

## Architecture explanation

The implemented architecture is layered:

- **Core and data:** configuration, orchestration, registries, artifacts, exports, CSV/XLSX ingestion, validation, schema/roles, quality, cleaning, and SQLite storage.
- **Analysis:** EDA, numeric/categorical summaries, Pearson correlations, IQR outliers, early/late trends, Plotly figures, and deterministic findings.
- **Applications:** declarative contracts, 16-spec catalogue, deterministic scikit-learn-free scoring, and approval-gated scikit-learn execution.
- **GenAI:** Pydantic schemas, context sanitization, strict prompts, grounding checks, deterministic fallback, and an opt-in Groq client.
- **Dashboard:** Streamlit upload, three product tabs, assistant tab, approval controls, result display, and local downloads.

Olist and banking code remain isolated under `src/domains/` and are not required by default. The legacy `src/models/` helpers are not used by the generic executor.

## Major technical decisions

### Why dataset-agnostic?

The previous Olist-deep MVP coupled the workflow to one dataset. The revised platform separates generic ingestion and analysis from any domain schema so the same workflow can accept structurally different real datasets once supplied and approved.

### Why explicit approvals?

Cleaning and application execution affect results in different ways. Separating their approvals prevents silent row/column removal, silent imputation, and model training merely because a dataset was uploaded.

### Why deterministic compatibility scoring?

Feasibility must be reproducible and reviewable. Python rules inspect roles, types, completeness, labels, cardinality, and time coverage. Groq cannot provide scores, gates, or feasibility decisions.

### Why deterministic GenAI fallback?

The platform must work without external services. Groq may only explain computed artifacts; fallback keeps the application useful when configuration, approval, validation, or grounding fails.

## Explanation topics for interviews

### How execution is gated

1. Upload is validated and registered with a preserved original frame.
2. Quality assessment and safe cleaning run automatically.
3. Destructive cleaning requires explicit action-name approval.
4. Target, feature, datetime, and text roles are confirmed by the user where required.
5. Compatibility and hard gates are computed by Python.
6. Application execution requires compatibility `ready`/`limited`; non-automatic apps need application approval and model-based apps need separate training approval.
7. Results are written to local artifacts before interpretation and export.

### How Groq is constrained

- No agents, tools, function calling, dynamic code, or dataset execution.
- No compatibility scores, metrics, targets, features, or feasibility decisions.
- `sanitize_context()` removes known raw-row keys before prompt construction.
- Structured JSON is parsed and validated with Pydantic schemas.
- Unsupported numeric/column claims trigger deterministic fallback.
- Live calls require explicit opt-in, configuration, and model approval; none have been run.

### How results are evaluated

- Classification/churn: accuracy, weighted precision/recall/F1; binary PR-AUC and majority-class baseline where applicable.
- Regression: MAE, RMSE, R2, and mean-baseline MAE.
- Forecasting: confirmed datetime/target, chronological aggregation and split, MAE/RMSE/MAPE, and last-value baseline.
- Segmentation/anomaly: cluster or anomaly summaries with explicit exploratory limitations.
- Text: confirmed labels for supervised tasks; theme discovery explicitly exploratory.

## Limitations to state clearly

- The platform is implemented, but no owner-supplied or explicitly approved real datasets were supplied for integration validation.
- Unit tests cover mechanics using small synthetic DataFrames; they do not validate model performance.
- No dataset-agnostic model performance has been measured or claimed in this document.
- Historical Olist results belong to the superseded optional example and are preserved only in `docs/VALIDATION_RESULTS.md`.
- No external service is active by default; Groq requires explicit configuration and model approval.
- Grounding is a conservative heuristic and can reject valid prose.
- The dashboard asks for an approved model during live opt-in, but the client enforces equality only when an approved model is passed.

## 30-second summary

MarketMind is a local, dataset-agnostic data intelligence platform that turns one CSV or XLSX dataset into validated profiles, quality reports, safe cleaning, deterministic findings, approval-gated predefined analyses, and optional grounded Groq explanations. It is implemented and unit-tested, but real-dataset integration validation and live Groq use remain pending owner-supplied data and explicit approval.
