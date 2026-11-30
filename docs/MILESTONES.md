# MarketMind Milestone Plan

> **Status:** Milestones 1–14 and Olist isolation (15) are implemented in the current codebase. Milestone 16 synthetic pipeline validation is complete on 24 owner-approved locally generated datasets; real-data integration validation remains pending. Milestone 17 documentation/checkpoint work is in progress. Synthetic results validate mechanics only and are not evidence of real-world model performance.

Sequential progress through approved milestones is pre-authorized. Major checkpoints still require the owner-defined stop/report/propose/wait workflow before Git operations.

## Status summary

| Milestone | Status |
|---|---|
| 1 — Constitution and roadmap revision | **Implemented** — `AGENTS.md` and documentation baseline revised. |
| 2 — Generic CSV/XLSX ingestion and dataset registry | **Implemented** — `src/data/ingestion.py`, `src/data/dataset_registry.py`. |
| 3 — Schema validation, type inference, and semantic role inference | **Implemented** — `src/data/validator.py`, `schema.py`, `roles.py`. |
| 4 — Data quality assessment and safe cleaning | **Implemented** — `src/data/quality.py`, `cleaning.py`. |
| 5 — Approved destructive cleaning and before/after reports | **Implemented** — approval-gated actions in `cleaning.py`, `DatasetManager.clean()`. |
| 6 — Automatic EDA, visualizations, trends, outliers, relationships, deterministic findings | **Implemented** — `src/analysis/dataset_eda.py`, `visualizations.py`. |
| 7 — Application contracts, registry, deterministic compatibility scoring, hard gates | **Implemented** — `src/applications/contracts.py`, `catalogue.py`, `compatibility.py`. |
| 8 — Groq foundation with structured schemas, mocked tests, fallback, no live calls | **Implemented** — `src/genai/schemas.py`, `client.py`, `prompts.py`, `validation.py`, `fallback.py`. |
| 9 — Conversational intent, recommendations, grounded explanations | **Implemented** — `src/genai/service.py`, `GenAIService.ask()`. |
| 10 — Generic application executor with separate ML approval | **Implemented** — `src/applications/executor.py`. |
| 11 — Catalogue wave 1 | **Implemented** — 14 non-text application ids in the catalogue and executor. |
| 12 — Catalogue wave 2 | **Implemented** — 3 text application ids in the catalogue and executor. |
| 13 — Dataset-agnostic Streamlit dashboard | **Implemented** — `src/dashboard/app.py` with three product tabs plus assistant tab. |
| 14 — CSV, HTML, and JSON exports | **Implemented** — `src/core/exports.py` and dashboard download buttons. |
| 15 — Olist isolation | **Implemented** — legacy logic remains under `src/domains/`; generic path has no Olist dependency. |
| 16 — Integration testing with structurally different real datasets | **Synthetic validation complete** — 24 approved local CSV/XLSX datasets, 0 issues; real-data validation pending. |
| 17 — Final documentation and checkpoint | **In progress** — docs are being aligned with current code; Git checkpoint awaits owner confirmation. |

## Detailed milestones

### 1. Constitution and roadmap revision — Implemented

- **Objective:** Replace the Olist-deep + banking-ready MVP scope with the dataset-agnostic MarketMind platform and establish documentation.
- **Outputs:** Revised `AGENTS.md`, `README.md`, architecture, execution flow, milestones, application catalogue, Groq policy, cleaning policy, dataset policy, development log, historical validation banner, demo guide, and portfolio narrative.
- **Acceptance:** Documentation reflects approved scope, stack, architecture, milestones, and boundaries.

### 2. Generic CSV/XLSX ingestion and dataset registry — Implemented

- **Objective:** Accept one CSV or XLSX dataset at a time without domain-specific assumptions.
- **Implementation evidence:** `src/data/ingestion.py::load_table()` reads paths and upload-like objects; `src/data/dataset_registry.py` preserves `original_frame` and tracks one current record; `DatasetManager.ingest()` wires validation and registration.
- **Tests:** `tests/test_data_ingestion.py`, `tests/test_core_orchestration.py`.
- **Acceptance:** No required filenames or schemas; XLSX uses `openpyxl`; data remains local.

### 3. Schema validation, type inference, and semantic role inference — Implemented

- **Objective:** Infer and expose schema, types, semantic roles, and candidates.
- **Implementation evidence:** `src/data/validator.py`, `src/data/schema.py`, `src/data/roles.py`, and `DatasetManager.confirm_roles()`.
- **Tests:** `tests/test_data_schema_roles.py`, `tests/test_data_validator.py`, `tests/test_core_orchestration.py`.
- **Acceptance:** Candidate targets are not silently selected; roles feed EDA and compatibility scoring.

### 4. Data quality assessment and safe cleaning — Implemented

- **Objective:** Assess quality and apply only safe predefined transformations automatically.
- **Implementation evidence:** `src/data/quality.py::assess_quality()` and `src/data/cleaning.py::build_cleaning_plan()`, `apply_safe_cleaning()`.
- **Tests:** `tests/test_data_quality_cleaning.py`.
- **Acceptance:** Only safe operations run automatically; original data preserved; quality changes computed.

### 5. Approved destructive cleaning and before/after reports — Implemented

- **Objective:** Add explicit approval-gated destructive cleaning.
- **Implementation evidence:** `apply_cleaning_plan(approved_actions=...)` skips non-safe actions unless named; `compare_quality()` reports before/after deltas; dashboard exposes the approval selection.
- **Tests:** `tests/test_data_quality_cleaning.py`.
- **Acceptance:** No destructive operation applies without explicit approval; cleaning approval is separate from application approval.

### 6. Automatic EDA, visualizations, trends, outliers, relationships, deterministic findings — Implemented

- **Objective:** Generate exploratory analysis and grounded findings without Groq.
- **Implementation evidence:** `src/analysis/dataset_eda.py::run_eda()`, `build_findings()`, and `src/analysis/visualizations.py`.
- **Tests:** `tests/test_analysis_dataset_eda.py` plus earlier EDA/report tests.
- **Acceptance:** Findings derive from computed outputs; EDA works with Groq disabled.

### 7. Application contracts, registry, deterministic compatibility scoring, hard gates — Implemented

- **Objective:** Define the predefined catalogue and rule-based feasibility engine.
- **Implementation evidence:** 16 specs in `src/applications/catalogue.py`; Pydantic contracts in `contracts.py`; Python-only scoring in `compatibility.py`.
- **Tests:** `tests/test_applications_contracts.py`, `tests/test_applications_compatibility.py`.
- **Acceptance:** Scores are feasibility indicators; hard gates override scores; no Groq-sourced scores.

### 8. Groq foundation with structured schemas, mocked tests, deterministic fallback, no live calls — Implemented

- **Objective:** Prepare optional Groq support without external calls or charges.
- **Implementation evidence:** `src/genai/schemas.py`, `client.py`, `prompts.py`, `validation.py`, `fallback.py`. `GroqClient.complete_json()` requires `allow_live=True` and usable configuration.
- **Tests:** `tests/test_genai_client.py`, `test_genai_schemas.py`, `test_genai_fallback.py`, `test_genai_validation.py`.
- **Acceptance:** Live calls disabled by default; app works without Groq; no agents/tools/function calling.

### 9. Conversational intent, recommendations, and grounded explanations — Implemented

- **Objective:** Allow grounded conversational exploration of computed artifacts.
- **Implementation evidence:** `src/genai/service.py::GenAIService.ask()` with schema validation and grounding fallback.
- **Tests:** `tests/test_genai_service.py`, `tests/test_genai_validation.py`.
- **Acceptance:** Groq does not select targets, compute metrics, decide feasibility, or execute applications.

### 10. Generic application executor with separate ML approval — Implemented

- **Objective:** Execute only explicitly approved catalogue applications.
- **Implementation evidence:** `src/applications/executor.py::execute_application()` checks compatibility and all approval flags before training.
- **Tests:** `tests/test_applications_executor.py`.
- **Acceptance:** No automatic training on upload/cleaning; unsupported applications cannot execute.

### 11. Catalogue wave 1: core analysis and tabular/ML applications — Implemented

- **Objective:** Implement data quality, statistical summaries, correlation, univariate/bivariate EDA, trends, outliers, classification, regression, segmentation, anomaly detection, forecasting, and churn analysis.
- **Implementation evidence:** 14 non-text ids in `src/applications/catalogue.py` with implementations in `executor.py`. Forecasting uses chronological split only; classification/churn report binary metrics where applicable.
- **Tests:** `tests/test_applications_compatibility.py`, `test_applications_contracts.py`, `test_applications_executor.py`, `test_applications_forecasting.py`.
- **Acceptance:** Supervised targets/features confirmed; time-based forecasting; baselines and limitations reported. No real-dataset performance claim is made.

### 12. Catalogue wave 2: text applications — Implemented

- **Objective:** Add sentiment analysis, text classification, and text theme discovery.
- **Implementation evidence:** Text ids use TF-IDF with logistic regression or KMeans in `executor.py`; theme discovery messages are explicitly exploratory.
- **Tests:** `tests/test_applications_text.py`.
- **Acceptance:** Labels require confirmation; theme discovery is labeled exploratory; no unapproved NLP stack additions.

### 13. Dataset-agnostic Streamlit dashboard with three product sections — Implemented

- **Objective:** Expose the platform through `1. Data & Quality`, `2. Explore & Understand`, and `3. Applications & Results`, plus a `Grounded Assistant` tab.
- **Implementation evidence:** `src/dashboard/app.py` calls `DatasetManager`, `rank_applications`, `execute_application`, and `GenAIService.ask()`.
- **Tests:** Core flows are covered through orchestration/application tests; no separate real-dataset UI validation has been performed.
- **Acceptance:** No domain-specific UI; approval boundaries visible and enforced in code.

### 14. CSV, HTML, and JSON exports — Implemented

- **Objective:** Export results and approved artifacts in CSV, HTML, and JSON formats.
- **Implementation evidence:** `src/core/exports.py`; dashboard download buttons for EDA JSON, numeric summary CSV, application result JSON, session context JSON, and HTML report.
- **Tests:** `tests/test_core_exports.py`, `tests/test_core_artifacts.py`.
- **Acceptance:** Exports contain computed/approved outputs; no PDF generation.

### 15. Olist isolation for regression testing and demonstration — Implemented

- **Objective:** Keep legacy Olist logic optional and isolated from the default dataset-agnostic path.
- **Implementation evidence:** Olist/ecommerce and banking code remains under `src/domains/`; generic ingestion, analysis, applications, and dashboard do not import those modules.
- **Tests:** Legacy domain tests remain in `tests/test_ecommerce_*.py` and `tests/test_banking_adapter.py`.
- **Acceptance:** Default workflow requires no Olist filenames, columns, metrics, or tasks; historical results remain historical only.

### 16. Integration testing with structurally different real datasets — Synthetic validation complete, real data pending

- **Objective:** Validate the platform on multiple structurally different datasets with and without target labels.
- **Status:** The owner explicitly approved locally generated synthetic datasets for pipeline validation on 2026-11-30. `src/data/synthetic.py`, `src/core/integration.py`, and `scripts/generate_synthetic_datasets.py` generated and validated 24 CSV/XLSX datasets across six scenarios with 0 issues and 384 application execution records. No real-world performance is claimed.
- **Inputs required for completion:** Approved real datasets from `docs/TEST_DATASETS.md`.
- **Acceptance:** No downloads without approval; synthetic results used only for mechanics and gates; failures reported honestly.

### 17. Final documentation and checkpoint — In progress

- **Objective:** Make the completed platform understandable, reproducible, and accurately documented, then report a major checkpoint.
- **Current work:** Docs are being aligned with actual modules, functions, 16 application ids, cleaning actions, Groq behavior, approval gates, and test status.
- **Acceptance:** All maintained docs match actual behavior; no unvalidated performance claims; Git operations wait for explicit owner confirmation.

## Dataset timing

- No dataset is assumed available.
- No external datasets were downloaded without explicit owner approval.
- Small synthetic DataFrames are allowed for isolated unit tests; owner-approved local synthetic datasets are also valid for pipeline and gate validation under the 2026-11-30 exception.
- They must not be used to claim model performance. Real-data integration validation with structurally different datasets and without target labels remains pending.
