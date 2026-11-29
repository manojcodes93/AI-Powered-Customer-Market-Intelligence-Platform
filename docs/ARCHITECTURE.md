# MarketMind Architecture

MarketMind is a local Python application organized into layered modules and domain adapters. The design keeps generic data work separate from domain-specific business rules.

## Layers

- `src/core/`: domain-independent configuration, profiling, registries, task recommendation, pipeline execution, and artifact helpers.
- `src/data/`: CSV loading, validation, cleaning, and SQLite storage. No domain-specific column names or business rules belong here.
- `src/analysis/`: generic exploratory data analysis and reusable Plotly reports.
- `src/domains/`: domain adapters. `ecommerce/` contains Olist rules. `banking/` is documentation-first and does not execute ML.
- `src/features/`: shared and domain-specific feature builders.
- `src/models/`: shared evaluation plus task implementations for segmentation, churn, forecasting, and review sentiment.
- `src/genai/`: optional grounded interpretation built only from actual artifacts and metrics.
- `src/dashboard/`: Streamlit application that exposes the workflow.
- `tests/`: pytest coverage for each major module.
- `docs/`: architecture, execution flow, development log, milestone details, and adapter contracts.
- `data/raw/`, `data/processed/`, and `artifacts/`: local-only and Git-ignored.

## Ownership Rules

- Generic modules must not know Olist or banking column names.
- Domain adapters own detection rules, task recommendations, feature definitions, and evaluation rules.
- Model modules own training and evaluation logic for approved tasks.
- GenAI modules may only summarize artifacts produced by earlier stages.
- The dashboard may call existing modules but must not contain business logic.

## Main Data Flow

Raw CSV files are loaded and validated, then profiled. Domain adapters inspect the generic profile and recommend tasks. An approved `PipelineSpec` is executed through registered steps. EDA reports describe the data before cleaning. Cleaning and feature engineering produce analysis-ready tables. Models produce metrics and artifacts. GenAI and the dashboard consume those artifacts without inventing results.

## Current Implementation Status

All approved milestones are implemented locally. The application includes ingestion, profiling, validation, SQLite storage, adapter contracts, rule-based recommendation, approved pipeline execution, Olist EDA, reproducible cleaning, leakage-aware feature engineering, four approved model tasks, banking adapter documentation, grounded interpretation, Streamlit dashboard, integration workflow, and pytest coverage.

`src/core/application.py` is the end-to-end orchestrator. It loads approved CSV tables, cleans them through the e-commerce adapter, profiles the cleaned tables, computes task recommendations, runs EDA and all four model tasks, saves local artifacts, and generates grounded interpretations from saved metric files.

`src/core/steps.py` exposes generic `profile`, `eda_report`, and `clean` steps for approved pipeline execution. `src/domains/ecommerce/tasks.py` owns Olist-specific task execution, artifact persistence, and grounded interpretation for dashboard-selected tasks. `src/dashboard/workflow.py` contains thin Streamlit-facing helpers plus a 1,000-row result-preview limiter; `src/dashboard/app.py` handles upload validation, profile display, recommendations, explicit approval, preparation pipeline execution, selected task execution, preview display, and safe artifact display. Full result tables remain in local artifacts.

Banking remains contract-only: no banking dataset was acquired or generated, and no banking ML was executed.
