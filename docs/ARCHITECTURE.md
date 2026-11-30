# MarketMind Architecture

> **Status:** The approved layered architecture is implemented for milestones 1–14 and Olist isolation (15). Real-dataset integration validation remains pending. Concrete module ownership below reflects the current code, not only the target design.

MarketMind is a local Python application organized into layered modules. Generic data work is separated from predefined applications, Groq explanation logic, presentation, and optional legacy domain implementations.

## 1. System architecture

```mermaid
flowchart TD
    U[User uploads one CSV or XLSX dataset] --> D[src/data<br/>ingestion, validation, schema and roles,<br/>quality, cleaning, SQLite storage]
    D --> C[src/core<br/>configuration, generic orchestration,<br/>registries, approval gates, artifacts]
    C --> A[src/analysis<br/>EDA, statistics, correlations, outliers,<br/>trends, deterministic findings]
    A --> F[Deterministic artifacts and findings]

    F --> APP[src/applications<br/>catalogue, contracts, compatibility scoring,<br/>predefined execution]
    APP --> G[Hard eligibility gates]
    G --> AU{User approved<br/>application?}
    AU -- No --> H[Hold: no execution or training]
    AU -- Yes --> M[src/models<br/>reusable algorithms and evaluation]
    M --> R[Results, metrics, predictions, limitations]
    R --> ART[artifacts/]

    F --> GEN[src/genai<br/>structured JSON schemas, grounding,<br/>validation, deterministic fallback]
    R --> GEN
    GEN --> UI

    C --> UI[src/dashboard<br/>three product sections]
    A --> UI
    APP --> UI
    R --> UI
    ART --> UI

    LEG[src/domains<br/>optional legacy/example Olist and banking] -. isolated .-> D
    LEG -. not required by default workflow .-> APP
```

**Current-code note:** the diagram preserves the approved conceptual layers. In the implemented generic path, `src/applications/executor.py` calls scikit-learn directly. The existing `src/models/` modules are retained from the prior Olist-focused scope and are not called by the generic application executor.

## 2. Approved directory structure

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

## 3. Layer responsibilities

| Layer | Responsibility |
|---|---|
| `src/core/` | Configuration, generic orchestration, registries, approval-gated pipelines, and artifacts. |
| `src/data/` | CSV/XLSX ingestion, validation, schema inference, semantic role inference, quality assessment, cleaning, and SQLite storage. No domain-specific column names or business rules belong here. |
| `src/analysis/` | EDA, statistics, correlations, outliers, trends, and deterministic findings. |
| `src/applications/` | Predefined analytical/ML application catalogue, input/output contracts, deterministic compatibility scoring, hard eligibility gates, and execution boundary. |
| `src/models/` | Retained reusable algorithms and evaluation helpers from the prior scope. No dataset-specific defaults belong in generic model modules; the current generic executor uses scikit-learn directly. |
| `src/genai/` | Groq client configuration, structured JSON schemas, prompt construction, validation, grounding, and deterministic fallback. |
| `src/dashboard/` | Streamlit interface with three product sections plus a grounded-assistant tab. Presentation and approval UI only; no business logic. |
| `src/domains/` | Optional legacy/example domain implementations. Olist and banking remain here but are not required by default workflows. |
| `tests/` | Pytest tests for every major module and integration boundary. |
| `docs/` | Architecture, execution flow, development log, milestone details, application contracts, Groq integration, cleaning policy, dataset policy, and portfolio material. |
| `data/raw/`, `data/processed/`, `data/integration/` | Local-only dataset areas; ignored by Git. |
| `artifacts/` | Local-only outputs such as profiles, findings, metrics, predictions, reports, and exports; ignored by Git. |

## 4. Implemented-module map

| File | Owns | Called by / receives | Produces / output goes next |
|---|---|---|---|
| `src/config.py` | Project root, data/artifact paths, supported suffixes, upload/preview limits, directory creation. | Imported by core and data modules. | Local paths and limits; `ensure_local_directories()` creates local-only folders. |
| `src/core/config.py` | `RuntimeSettings` and `get_settings()`. | Generic runtime callers. | Frozen settings dataclass derived from `src/config.py`. |
| `src/core/orchestration.py` | `DatasetManager` and `DatasetSession`; one active dataset state. | Dashboard calls `ingest()`, `clean()`, `confirm_roles()`, `analyze()`, `context()`, and persistence helpers. | Profiles, cleaning reports, EDA, Groq-safe context, SQLite persistence. |
| `src/core/artifacts.py` | Local artifact paths and JSON/CSV writers. | Dashboard, prompts, tests. | Files under `artifacts/` via `artifact_path()`, `save_json()`, `load_json()`, `save_dataframe()`. |
| `src/core/exports.py` | CSV, JSON, and HTML exports. | Dashboard export buttons and tests. | `export_csv()`, `export_json()`, `render_html_report()`, `export_html()` write local downloadable artifacts. |
| `src/core/integration.py` | End-to-end validation harness for generated datasets. | `scripts/generate_synthetic_datasets.py` and integration tests. | `IntegrationReport`, stage results, compatibility/execution records, and local validation exports. |
| `src/data/ingestion.py` | `load_table()` for CSV/XLSX paths and uploaded file-like objects. | `DatasetManager.ingest()`. | `LoadedTable` with name, frame, source type, suffix. |
| `src/data/dataset_registry.py` | `DatasetRecord` and in-memory `DatasetRegistry`. | `DatasetManager`. | Dataset IDs, working frame, preserved `original_frame`, metadata. |
| `src/data/validator.py` | Generic structural validation of DataFrames. | `DatasetManager.ingest()`. | `ValidationResult` with errors/warnings. |
| `src/data/schema.py` | Logical-type inference, column normalization, `SchemaResult`. | `DatasetManager`, EDA, compatibility. | Column schemas, original-name mapping, role bundles. |
| `src/data/roles.py` | Deterministic role suggestions and `confirm_roles()`. | Schema inference, orchestration, compatibility, tests. | `RoleInference`, `ConfirmedRoles`, target/feature/datetime/text candidates. |
| `src/data/quality.py` | Missingness, duplication, outliers, issues, and `compare_quality()`. | Orchestration, EDA, compatibility, cleaning. | `QualityReport` and before/after deltas. |
| `src/data/cleaning.py` | Cleaning plan and application of safe/approval-gated actions. | `DatasetManager.clean()`, tests. | `CleaningAction`, `CleaningResult`, applied/skipped actions, changes, quality comparison. |
| `src/data/storage.py` | Validated SQLite table read/write. | `DatasetManager.persist_dataset()` / `load_persisted()`. | Local `data/processed/marketmind.db` tables. |
| `src/data/synthetic.py` | Reproducible clean/problematic dataset generator for six scenarios. | Validation script and tests. | CSV/XLSX files under ignored `data/integration/` with metadata. |
| `src/analysis/dataset_eda.py` | `run_eda()`, `EDAResult`, `Finding`, deterministic summaries, correlations, outliers, trends. | `DatasetManager.analyze()`, tests. | EDA dicts, findings, and Plotly JSON consumed by dashboard and Groq context. |
| `src/analysis/visualizations.py` | Plotly JSON for numeric distributions, categorical counts, and datetime trends. | `dataset_eda.py`. | Figure JSON strings stored in `EDAResult.plots`. |
| `src/applications/contracts.py` | Pydantic contracts for specs, compatibility, approval, and execution. | Catalogue, compatibility, executor, dashboard. | Typed application and execution objects. |
| `src/applications/catalogue.py` | The 16 `APPLICATION_SPECS` and lookup helpers. | Compatibility, executor, dashboard. | Canonical application IDs, gates, metrics, limitations. |
| `src/applications/compatibility.py` | `score_compatibility()` and `rank_applications()`. | Dashboard and executor. | Deterministic status, score, reasons, missing/confirmation lists. Never uses Groq. |
| `src/applications/executor.py` | `execute_application()` and predefined scikit-learn implementations. | Dashboard after explicit approval. | `ExecutionResult` metrics/artifacts/messages; blocked or error results when gates fail. |
| `src/genai/schemas.py` | Pydantic schemas for intent, recommendations, explanations, and assistant responses. | Client, service, validation, dashboard. | Structured JSON contracts. |
| `src/genai/client.py` | Groq environment loading and `GroqClient.complete_json()` approval gates. | `GenAIService`. | JSON object or `GroqUnavailableError`; no call by default. |
| `src/genai/prompts.py` | `sanitize_context()`, artifact loading, system/user/interpretation prompts. | `GenAIService`. | Row-excluded prompt context and strict instructions. |
| `src/genai/validation.py` | `parse_model_json()` and `validate_grounding()`. | `GenAIService`. | Pydantic response or rejection; grounding issues. |
| `src/genai/fallback.py` | Deterministic intent, recommendations, and explanation. | `GenAIService`. | Fallback responses when live mode is off or rejected. |
| `src/genai/service.py` | `GenAIService.ask()` orchestration. | Dashboard assistant tab. | `AssistantResponse` in `live` or `fallback` mode with sources and warnings. |
| `src/dashboard/app.py` | Streamlit upload, three product tabs, assistant tab, approval controls, result display, downloads. | User via `streamlit run src/dashboard/app.py`. | Calls core/data/analysis/application/GenAI functions; writes local artifacts. |
| `src/models/` | Historical reusable model helpers from the prior scope. | Legacy `src/domains/ecommerce/legacy_application.py` and `src/domains/ecommerce/tasks.py`. | Not part of the current generic executor path. |
| `src/domains/` | Optional Olist/ecommerce and banking adapters. | Legacy regression/demo paths only. | Isolated examples; never required by default workflows. |

## 5. Module ownership rules

For every new module, documentation or module-level explanation must state what the file does, why it exists, which file calls it, which files it depends on, what data it receives, what output it produces, and where that output goes next.

| Module area | Receives | Produces | Called by | Depends on | Output goes next |
|---|---|---|---|---|---|
| `src/core/` | Configuration, dataset identifiers, user approval state, registered components | Orchestrated pipeline state and artifact references | Dashboard, tests | Config, registries, artifact helpers | Analysis, applications, dashboard |
| `src/data/` | One CSV or XLSX upload, or generated local validation data | Validated frames, schema, roles, quality report, cleaned frame, SQLite records | Core orchestration, integration harness, dashboard | Pandas, openpyxl, SQLite | `src/analysis/` and `src/core/` artifacts |
| `src/analysis/` | Validated/cleaned frames, schema and roles | Statistics, plots, relationships, trends, outliers, deterministic findings | Core orchestration | Data contracts, Plotly, Pandas/NumPy | Findings, `src/genai/`, dashboard, exports |
| `src/applications/` | Frame, roles, quality, schema, catalogue contracts | Compatibility results, hard gate decisions, approved execution requests | Dashboard | Application contracts, deterministic rule engine, scikit-learn | Result artifacts and grounded interpretation |
| `src/models/` | Legacy prepared features and confirmed targets from prior workflows | Legacy models, metrics, predictions | Legacy workflow and Olist tasks | Scikit-learn, evaluation helpers | Historical artifacts only; not the generic executor path |
| `src/genai/` | Schema, profiles, summaries, findings, compatibility results, metric artifacts | Validated structured JSON or deterministic fallback explanation | Dashboard | Pydantic, Groq SDK when enabled | Dashboard and interpretation artifacts |
| `src/dashboard/` | User uploads, confirmations, approvals, artifact paths | Views and approved execution requests | User via Streamlit | Core, data, analysis, applications, genai | User, local artifacts |
| `src/domains/` | Optional legacy domain inputs | Legacy/example rules and demonstration outputs | Optional regression/demo paths only | Generic primitives | Isolated examples; never required by default path |

## 6. Ownership constraints

- Generic modules in `src/core/` and `src/data/` must not contain Olist filenames, Olist columns, banking columns, or domain business rules.
- `src/analysis/` must derive findings from computed artifacts only.
- `src/applications/` owns catalogue contracts and deterministic compatibility scoring. Scores must never be requested from or accepted from Groq.
- Supervised targets and relevant features require explicit user confirmation before execution.
- Forecasting requires a confirmed datetime column and numeric target, and uses time-based validation only.
- `src/genai/` must not perform agents, tool calling, function calling, dynamic code generation, dataset execution, feasibility decisions, metric generation, or ungrounded claims.
- The dashboard must not bypass approval gates.
- Olist and banking rules stay isolated in `src/domains/` and are not part of the generic contract.

## 7. Olist isolation

Olist is an optional historical example:

- No default workflow requires Olist filenames, schemas, columns, metrics, or tasks.
- The generic engine works without any Olist-specific knowledge.
- Olist-specific logic is permitted only under `src/domains/` for regression testing and demonstration.
- Historical Olist results are preserved as historical only in `docs/VALIDATION_RESULTS.md` and must not be presented as validation of the dataset-agnostic platform.
- Milestone 15 isolation is implemented; no Olist data is required for CSV/XLSX upload, profiling, cleaning, EDA, application ranking, execution, or export.

## 8. Current status

Implementation covers milestones 1–14 and Olist isolation (15). Milestone 16 synthetic pipeline validation is complete through `src/data/synthetic.py`, `src/core/integration.py`, and `scripts/generate_synthetic_datasets.py`; real-data integration validation remains pending because no owner-supplied or explicitly approved real datasets were provided. Milestone 17 documentation is in progress. No real-dataset integration or performance result is claimed here.
