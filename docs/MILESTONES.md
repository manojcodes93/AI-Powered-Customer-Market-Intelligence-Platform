# MarketMind Milestone Plan

This document expands the milestone list in `AGENTS.md`. Sequential progress through approved milestones is pre-authorized; major checkpoints govern reporting and Git pushes.

Current checkpoint: Portfolio readiness documentation and Streamlit presentation polish; awaiting next explicit Git checkpoint.
Last pushed checkpoint: Real Olist validation and dashboard responsiveness (`665bba9`).

## Milestones

| # | Milestone | Objective and expected inputs | Deliverables / files | Testing strategy | Acceptance criteria |
|---:|---|---|---|---|---|
| 1 | Project initialization and GitHub setup | Establish the public repository and local Git checkout. Inputs: approved repository URL. | Cloned repository, committed `AGENTS.md`. | Verify Git remote and commit history. | Repository connected to `origin/main`; constitution committed at checkpoint. |
| 2 | Constitution revision and multi-domain planning | Update the controlling document for domain-aware scope. Inputs: approved multi-domain direction and milestone plan. | Revised `AGENTS.md`, `docs/MILESTONES.md`, `docs/DOMAIN_ADAPTERS.md` skeleton. | Review document contents against approved decisions. | Owner approves revision; changes committed at a Git checkpoint. |
| 3 | Generic ingestion, profiling, validation, and SQLite storage | Build domain-independent data intake and storage. Inputs: CSV files with headers. | `src/data/loader.py`, `src/data/validator.py`, `src/data/cleaner.py`, `src/data/storage.py`, `src/core/profiling.py`, `tests/test_data_*.py`. | pytest for loaders, validators, profiler, and SQLite writes. | CSV ingestion works; profile reports dtypes, missingness, cardinality, and date ranges; SQLite storage works; no domain column names in generic modules. |
| 4 | Domain adapter interface and rule-based task recommender | Define adapter contracts and rule-based task matching. Inputs: generic profile from Milestone 3. | `src/domains/base.py`, `src/core/registry.py`, `src/core/recommender.py`, `src/core/pipeline.py`, tests. | pytest for recommender rules and pipeline execution with a fixture profile. | Recommender maps profile patterns to tasks; only approved pipeline specs execute; no AutoML, agents, or orchestration framework is introduced. |
| 5 | E-commerce adapter and Olist dataset acquisition | Bind the generic core to Olist. Inputs: approved official Olist GitHub source. | `src/domains/ecommerce/adapter.py`, 8 approved CSVs in `data/raw/olist/`. | Adapter detection tests against recorded headers; verify 8 non-empty files. | Exact 8 approved files present; geolocation excluded; data ignored by Git; adapter recognizes Olist schema. |
| 6 | Exploratory Data Analysis and reusable reports | Produce generic EDA outputs. Inputs: validated datasets and SQLite tables. | `src/analysis/eda.py`, `src/analysis/reports.py`, tests. | pytest for summary generation and figure metadata. | Numeric, categorical, time, and text summaries produce Plotly outputs; no domain logic in generic EDA. |
| 7 | Data cleaning and preprocessing | Make cleaning reproducible and explicit. Inputs: EDA findings and raw tables. | Updates to `src/data/cleaner.py`, cleaning tests. | pytest for missing values, duplicates, invalid dates, and status handling. | Cleaning decisions are documented; outputs are reproducible; tests pass. |
| 8 | Feature engineering | Build shared and domain-specific features without leakage. Inputs: cleaned tables. | `src/features/` shared builders, `src/domains/ecommerce/features.py`, tests. | pytest for feature values, date windows, and leakage boundaries. | Shared and domain features are separated; leakage windows explicit; tests verify feature outputs. |
| 9 | Customer segmentation | Group customers using behavioral features. Inputs: engineered customer features. | `src/models/segmentation.py`, segmentation report artifacts, tests. | pytest for feature preparation, model fitting, and cluster summaries. | RFM/KMeans workflow tested; cluster profiles generated; algorithm choice and limitations documented. |
| 10 | Customer churn prediction | Predict inactivity-based churn. Inputs: customer order history and 180-day windows. | `src/models/churn.py`, churn report artifacts, tests. | pytest for window construction, label rules, and time-based split. | `customer_unique_id` used; 180-day windows unchanged; canceled/unavailable excluded; time-based split; ROC-AUC and PR-AUC reported. |
| 11 | Sales forecasting | Forecast time-aggregated sales. Inputs: order dates and revenue. | `src/models/forecasting.py`, forecast report artifacts, tests. | pytest for chronological split and metric computation. | Time-based validation only; lag-based features; MAE, RMSE, and MAPE compared with a baseline; no random split. |
| 12 | Customer review NLP/sentiment analysis | Extract signal from review text. Inputs: `olist_order_reviews_dataset.csv` and ratings. | `src/models/nlp.py`, NLP report artifacts, tests. | pytest for text cleaning, vectorizer output, and model metrics. | Preprocessing documented; TF-IDF plus classical classifier; metrics reported; no transformers unless separately approved. |
| 13 | Banking domain adapter documentation and execution boundary | Define banking contracts without executing banking ML. Inputs: domain requirements and no fake data. | Completed `docs/DOMAIN_ADAPTERS.md` banking section, `src/domains/banking/adapter.py` contract. | Review against schema, task, feature, metric, and privacy requirements. | Schema requirements, recommendations, features, privacy rules, and boundaries documented; no banking ML executed. |
| 14 | GenAI grounded interpretation | Summarize actual pipeline results safely. Inputs: approved artifacts, metrics, and reports. | `src/genai/prompts.py`, `src/genai/interpreter.py`, tests. | pytest for artifact-only prompt construction and fallback behavior. | Prompts built only from artifacts/metrics; deterministic fallback exists; no invented results or secret exposure. |
| 15 | Interactive dashboard | Expose the workflow through Streamlit. Inputs: completed core, adapters, and artifacts. | `src/dashboard/app.py`, page modules, tests. | pytest or Streamlit app smoke checks. | Upload → profile → recommend → approve → run → results works; artifacts displayed safely. |
| 16 | Integration and testing | Verify the full application as one system. Inputs: all implemented modules. | Integration tests and fixes. | Full pytest suite, import checks, data-flow checks, error-handling checks. | End-to-end flow passes; no datasets committed; failures reported honestly. |
| 17 | Final documentation | Make the project understandable and reproducible. Inputs: completed implementation and reports. | Final `README.md`, architecture, execution flow, development log, milestone, and adapter documents. | Document review against implementation. | All maintained documents are accurate and complete. |

## Dataset acquisition timing

- Olist dataset acquisition occurs in Milestone 5 only.
- Banking ML execution remains deferred until a real anonymized dataset is supplied and approved.
- No fake or synthetic datasets will be generated for model execution.
- Raw and processed datasets remain local-only and Git-ignored.

## Completion status

Milestones 1–17 were committed at `2e3b31b`, audit remediation at `0ae60bd`, and real-data validation plus dashboard responsiveness at `665bba9`. Portfolio-readiness documentation and presentation polish are local and await the next explicit Git checkpoint.

Full pytest result after portfolio-readiness presentation helpers: `133 passed, 1 warning`. The warning comes from the external `anyio` pytest plugin.

Actual validated Olist results after audit remediation:

- Segmentation: KMeans, 3 clusters, silhouette `0.7192`, cluster sizes `2856 / 89102 / 3025`.
- Churn: ROC-AUC `0.5809`, PR-AUC `0.9897`, PR-AUC baseline `0.9871`, F1 `0.7730`, accuracy `0.6324`, precision `0.9897`, recall `0.6342`. Always-positive baseline: accuracy `0.9871`, F1 `0.9935`.
- Forecasting: model MAE `5471.07`, RMSE `6757.47`, MAPE `46.92%`; MAE/RMSE use all 145 test rows, MAPE uses 141 nonzero rows. Lag-1 persistence MAE `6288.12`, RMSE `8064.85`, MAPE `24.82%`. The model improves absolute error but loses on MAPE.
- Review sentiment: F1 `0.9063`, precision `0.9412`, recall `0.8740`, ROC-AUC `0.9470`, PR-AUC `0.9618`, positive-rate baseline `0.6144`; 5,952 duplicate reviews removed before splitting.

Historical pre-audit results remain superseded because churn validation windows overlapped, PR-AUC lacked a prevalence baseline, average order value was computed as item-price mean, forecast MAPE omitted row accounting, and sentiment splitting could contain duplicate text.
