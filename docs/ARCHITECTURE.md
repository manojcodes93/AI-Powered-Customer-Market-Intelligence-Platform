# MarketMind Architecture

MarketMind is a local Python application organized into layered modules and domain adapters. The design keeps generic data work separate from domain-specific business rules.

## System architecture

```mermaid
flowchart LR
    CSV[Approved Olist CSVs / Dashboard Uploads] --> Loader[src/data/loader.py]
    Upload[Streamlit file_uploader] --> Validator[src/data/validator.py]
    Loader --> Clean[src/domains/ecommerce/cleaning.py]
    Validator --> Profile[src/core/profiling.py]
    Clean --> Profile
    Profile --> Registry[src/core/registry.py]
    Registry --> Recommender[src/core/recommender.py]
    Recommender --> Pipeline[src/core/pipeline.py + steps.py]
    Pipeline --> EDA[src/analysis/eda.py + reports.py]
    Clean --> Features[src/features/builders.py + domains/ecommerce/features.py]
    Features --> Models[src/models/*]
    EDA --> Artifacts[artifacts/]
    Models --> Artifacts
    Artifacts --> GenAI[src/genai/interpreter.py]
    Artifacts --> Dashboard[src/dashboard/app.py]
    Dashboard --> Tasks[src/domains/ecommerce/tasks.py]
    Tasks --> Models
```

## Layers

| Layer | Responsibility |
|---|---|
| `src/core/` | Domain-independent configuration, profiling, registries, task recommendation, pipeline execution, and artifact helpers. |
| `src/data/` | CSV loading, validation, cleaning, and SQLite storage. No domain-specific column names or business rules belong here. |
| `src/analysis/` | Generic EDA and reusable Plotly report generation. |
| `src/domains/` | Domain adapters. `ecommerce/` owns Olist rules; `banking/` is contract-only and does not execute ML. |
| `src/features/` | Shared feature primitives. Olist-specific definitions live in `src/domains/ecommerce/features.py`. |
| `src/models/` | Shared evaluation plus approved task implementations. |
| `src/genai/` | Artifact-only interpretation and prompt construction. |
| `src/dashboard/` | Streamlit presentation, validation display, approval gate, and result discovery. |
| `tests/` | Pytest coverage for major modules and integration behavior. |
| `docs/` | Architecture, execution flow, validation results, demo guide, portfolio material, and development history. |
| `data/raw/`, `data/processed/`, `artifacts/` | Local-only and Git-ignored. |

## Major module responsibilities

| Module | Receives | Produces | Called by |
|---|---|---|---|
| `src/data/loader.py` | Approved CSV directory | Name-to-DataFrame mapping | `src/core/application.py` |
| `src/data/validator.py` | Uploaded DataFrame | Validation result | `src/dashboard/app.py` |
| `src/core/profiling.py` | One or more DataFrames | Generic column profile | Workflow and dashboard |
| `src/core/registry.py` | Adapter instances | Domain/task registries | Recommender and pipeline code |
| `src/core/recommender.py` | Generic profile | Task candidates | Application and dashboard workflow |
| `src/core/pipeline.py` | Approved `PipelineSpec` | Registered step outputs | Dashboard preparation pipeline |
| `src/core/steps.py` | Generic pipeline context | Profile, EDA, cleaned frame | `src/core/pipeline.py` |
| `src/analysis/reports.py` | DataFrame | Plotly report summaries | Full workflow and pipeline steps |
| `src/domains/ecommerce/cleaning.py` | Olist tables | Cleaned tables with validity flag | Application, task layer, dashboard helpers |
| `src/domains/ecommerce/features.py` | Cleaned Olist tables | RFM, churn, revenue, forecast features | Models and task layer |
| `src/domains/ecommerce/tasks.py` | Uploaded frames plus approval | Model results, artifacts, interpretations | Dashboard workflow |
| `src/models/*` | Feature frames | Trained models, metrics, predictions | Application and task layer |
| `src/genai/interpreter.py` | Saved artifact paths | Grounded interpretation | Application and task layer |
| `src/dashboard/app.py` | User uploads and approval | Streamlit views and artifact discovery | User via Streamlit |

## Ownership rules

- Generic modules must not know Olist or banking column names.
- Domain adapters own detection rules, task recommendations, feature definitions, and evaluation rules.
- Model modules own training and evaluation logic for approved tasks.
- GenAI modules may only summarize artifacts produced by earlier stages.
- The dashboard may call existing modules but must not contain business logic.
- Result preview limits live in the dashboard layer; full outputs remain in local artifacts.

## How data moves

1. **Local full workflow:** `run_full_workflow()` loads the eight approved CSVs, cleans them using Olist rules, profiles the cleaned tables, recommends tasks, generates EDA artifacts, and runs all four models.
2. **Dashboard workflow:** uploaded files are validated, merged into a union profile, and matched to executable tasks. After approval, the selected task is delegated to `src/domains/ecommerce/tasks.py`.
3. **Model outputs:** metrics and prediction files are written under `artifacts/<task>/`. Interpretations are generated from those files, not from live model objects or unvalidated text.
4. **Presentation:** the dashboard shows metric cards, raw JSON in expanders, 1,000-row table previews, grounded interpretation, and saved artifact paths.

## Current implementation status

All approved milestones are implemented and pushed. The application includes ingestion, profiling, validation, SQLite storage, adapter contracts, rule-based recommendation, approved pipeline execution, Olist EDA, reproducible cleaning, leakage-aware feature engineering, four approved model tasks, banking adapter documentation, grounded interpretation, Streamlit dashboard, integration workflow, and pytest coverage.

`src/core/application.py` is the end-to-end batch orchestrator. `src/domains/ecommerce/tasks.py` is the approved single-task execution boundary for the dashboard. Banking remains contract-only: no banking dataset was acquired or generated, and no banking ML was executed.
