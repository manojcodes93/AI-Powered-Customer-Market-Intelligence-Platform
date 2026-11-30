# MarketMind

> **Status:** The dataset-agnostic platform core is implemented through milestones 1–14, with Olist isolation implemented under milestone 15 and the current Application Intelligence and Analytical Quality Improvement workstream in place. Real-dataset integration validation is still pending owner-supplied or explicitly approved datasets. Groq is optional and disabled by default; the application works without it.

MarketMind is a local data intelligence platform for exploring **one CSV or XLSX dataset at a time**. It validates and profiles uploaded data, performs safe automatic cleaning, generates exploratory analysis and deterministic findings, offers optional grounded conversational exploration, and executes only predefined analytical or machine-learning applications after explicit user approval.

The platform is dataset-agnostic: there are no required filenames, fixed schemas, domain-specific columns, or Olist-specific defaults in the default workflow. Olist is retained only as an optional historical example and regression case.

## 1. Product scope

The implemented flow is:

```text
upload → validation → schema/role inference → quality assessment
→ safe cleaning → approved destructive cleaning → EDA/findings
→ compatibility → approval → predefined execution → results/exports
```

Key boundaries:

- One active dataset at a time; uploading a new file in the dashboard clears the previous session state.
- CSV and XLSX are the initial input formats (`load_table` rejects other suffixes).
- Automated profiling, cleaning, EDA, and deterministic findings work without Groq.
- No model trains merely because a dataset was uploaded or cleaned.
- Compatibility scores are calculated by Python rules in `src/applications/compatibility.py`, never by Groq.
- Groq may only explain approved artifacts and computed findings.
- Raw dataset rows are **not** sent to Groq by default; `sanitize_context()` removes known row-level keys.
- No live Groq calls occur in the default path. A live call requires `allow_live=True`, a configured key/model, and a nonblank explicitly approved model that matches configuration.

## 2. Implemented capabilities

### Data and quality (`1. Data & Quality` tab)

- Upload one CSV or XLSX file from the sidebar.
- `DatasetManager.ingest()` loads the file, validates generic structure, registers it with an in-memory `DatasetRegistry`, infers schema/roles, assesses quality, and builds a cleaning plan.
- Safe cleaning runs automatically through `DatasetManager.clean()`; destructive actions are skipped until explicitly approved.
- The dashboard shows schema, role suggestions, applied/skipped cleaning actions, computed quality comparison, and the working-frame preview.
- Destructive cleaning approval is separate: select actions and click **Apply approved destructive cleaning**.
- Target, feature, datetime, and text roles are stored only after **Confirm roles** calls `DatasetManager.confirm_roles()`.

### Exploration (`2. Explore & Understand` tab)

- `DatasetManager.analyze()` calls `run_eda()` to compute numeric and categorical summaries, Pearson correlations, 1.5×IQR outlier values, early/late datetime trends, deterministic findings, and Plotly JSON figures.
- Findings are generated from computed profile, quality, and EDA outputs only.
- EDA runs without Groq. The dashboard offers JSON and CSV downloads for computed results.

### Applications (`3. Applications & Results` tab)

- `rank_applications()` scores all 16 catalogue applications with deterministic Python rules, hard eligibility gates, role-specific warnings, and a compatibility fingerprint.
- Status labels are `ready`, `limited`, `needs_information`, and `unsupported`. Scores are feasibility indicators, not accuracy estimates. Warnings can force a `limited` status.
- Catalogue contracts carry truthful metadata: algorithm, baseline strategy, required input roles, output artifacts, implementation status, and limitations.
- `execute_application()` refreshes stale compatibility results before enforcing approval gates. Model-based applications require separate model-training approval; supervised applications require confirmed target and features; forecasting requires a confirmed datetime and target.
- Automatic applications return aggregate artifacts only. Model-based applications use scikit-learn directly inside `src/applications/executor.py`.
- Every execution result includes a deterministic interpretation built from computed metrics, artifacts, messages, and contract metadata; it is not a Groq output.
- Execution results are saved under `artifacts/<dataset_id>/` and exposed as a JSON download.

### Grounded assistant (`Grounded Assistant` tab)

- `GenAIService.ask()` returns deterministic fallback by default.
- A live call is opt-in via **Allow a live Groq call for the next question** and requires a nonblank explicitly approved model name that matches configuration.
- Live responses are parsed into Pydantic schemas, checked by `validate_grounding()`, and replaced by fallback if validation fails. Recommendation and finding ids are validated against the supplied context.
- Fallback recommendations include computed reasons and warnings from compatibility results.
- Live mode has not been used in this project; no API charges or external-model results are claimed.

### Exports and persistence

- Dashboard downloads: EDA JSON, numeric-summary CSV, application-result JSON, session-context JSON, and an HTML report.
- Programmatic helpers: `src/core/exports.py` provides `export_csv()`, `export_json()`, `render_html_report()`, and `export_html()`; `src/core/artifacts.py` provides `artifact_path()`, `save_json()`, `load_json()`, and `save_dataframe()`.
- `DatasetManager.persist_dataset()` and `load_persisted()` use the local SQLite database at `data/processed/marketmind.db`.

## 3. Approved technology stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- SQLite
- Git and GitHub
- pytest
- python-dotenv
- Pydantic
- openpyxl for XLSX ingestion
- Groq SDK for structured JSON language understanding and explanation

Prohibited unless explicitly approved: PostgreSQL, Docker, Kubernetes, unnecessary microservices or cloud infrastructure, autonomous agents, agent frameworks, LangGraph, tool calling, function calling, dynamic Python generation, arbitrary code execution, orchestration frameworks, plugin marketplaces, universal AutoML, multi-table processing in the initial version, and PDF reports.

XGBoost, PyTorch, NLTK, Hugging Face Transformers, `xlrd`, market-basket libraries, and PDF libraries are not enabled by this revision.

## 4. Repository layout

```text
market-mind/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── config.py
│   ├── core/
│   ├── data/
│   ├── analysis/
│   ├── applications/
│   ├── models/
│   ├── genai/
│   ├── dashboard/
│   └── domains/
├── tests/
├── docs/
├── data/
│   ├── raw/
│   ├── processed/
│   └── integration/
└── artifacts/
```

`data/` and `artifacts/` are local-only and Git-ignored. Secrets, raw datasets, processed datasets, and generated outputs must never be committed.

See `docs/ARCHITECTURE.md` for the implemented-module map and layer ownership rules.

## 5. Setup and run

Run all commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
streamlit run src/dashboard/app.py
```

Do not quote a test result unless it was actually produced in the current environment. Reported implementation-checkpoint results are recorded in `docs/DEVELOPMENT_LOG.md`.

Groq is optional. For future live use, copy `.env.example` to `.env` and configure:

```text
GROQ_ENABLED
GROQ_API_KEY
GROQ_MODEL
GROQ_TIMEOUT_SECONDS
```

Never commit `.env` or expose secret values. Live calls remain disabled in the default path until configuration and explicit model approval are in place. Until then, the application remains fully functional with deterministic fallback.

## 6. Current implementation status

- Milestones 1–14 are implemented in the dataset-agnostic codebase.
- Milestone 15 (Olist isolation) is implemented: default ingestion, analysis, applications, and dashboard do not require Olist files, schemas, columns, metrics, or tasks.
- Milestone 16 synthetic pipeline validation is complete: 24 locally generated CSV/XLSX datasets were validated end to end with 0 reported issues; real-data integration validation remains pending because no owner-supplied or approved real datasets were provided.
- Milestone 17 (final documentation and checkpoint) is in progress. Git operations still require explicit owner confirmation.
- The current Application Intelligence and Analytical Quality Improvement workstream adds truthful application metadata, analytical warnings, compatibility fingerprint refresh, stronger baselines and diagnostics, deterministic result interpretations, dashboard presentation helpers, and Groq id/model hardening.
- Verification was synthetic and mocked only; no real-dataset performance or live Groq result is claimed. Current verification totals are recorded in `docs/VALIDATION_RESULTS.md`.
- Historical Olist work is retained for optional demonstration and regression testing only. It is not evidence of validation for the revised platform.
- Historical Olist results are preserved in `docs/VALIDATION_RESULTS.md` behind a historical-only banner.

## 7. Governance

`AGENTS.md` is the controlling project document. Routine implementation is authorized within the approved scope. Major architecture, scope, dataset, security, cost, and external-service decisions require owner input.

Commits and pushes occur only at major checkpoints after explicit owner confirmation. A proposed commit message alone is not permission to commit or push.

## 8. Documentation index

- `docs/ARCHITECTURE.md` — implemented-module map, architecture, and ownership rules.
- `docs/EXECUTION_FLOW.md` — actual functions, dashboard flow, and approval boundaries.
- `docs/MILESTONES.md` — 17 approved milestones with current status.
- `docs/APPLICATION_CATALOGUE.md` — 16 application contracts, gates, and compatibility rules.
- `docs/GROQ_INTEGRATION.md` — actual schemas, sanitization, validation, fallback, and live-call gates.
- `docs/CLEANING_POLICY.md` — actual safe and approval-gated cleaning actions.
- `docs/TEST_DATASETS.md` — real-dataset validation policy; integration validation pending.
- `docs/DEVELOPMENT_LOG.md` — development history and the 2026-11-30 implementation entry.
- `docs/DOMAIN_ADAPTERS.md` — legacy/optional Olist and banking adapters.
- `docs/VALIDATION_RESULTS.md` — current synthetic/mocked verification totals and historical-only Olist results.
- `docs/DEMO_GUIDE.md` — actual app flow; real-dataset demo awaits owner-supplied data.
- `docs/PORTFOLIO.md` — implemented-but-not-real-dataset-validated narrative.
