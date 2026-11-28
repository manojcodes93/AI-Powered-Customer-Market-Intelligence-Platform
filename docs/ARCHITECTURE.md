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

Implemented through Milestone 6: ingestion, profiling, validation, SQLite storage, adapter contract, rule-based recommender, approved pipeline runner, e-commerce adapter, Olist acquisition, and generic EDA reports.

Remaining roadmap: cleaning, feature engineering, four approved model tasks, banking adapter documentation, grounded GenAI interpretation, dashboard, integration testing, and final documentation.
