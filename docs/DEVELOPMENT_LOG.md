# MarketMind Development Log

## 2026-11-28

### Governance

The project owner authorized autonomous implementation of the remaining approved scope. Routine implementation, debugging, dependency installation within the approved stack, testing, and documentation may proceed without per-task approval. Major architectural, scope, dataset, external-service, cost, and security decisions still require owner input. GitHub commits and pushes remain checkpoint-based and require explicit confirmation.

`AGENTS.md` was updated to reflect this governance change.

### Completed milestones

- Milestone 1: Project initialization and GitHub setup.
- Milestone 2: Constitution revision and multi-domain planning.
- Milestone 3: Generic ingestion, profiling, validation, and SQLite storage.
- Milestone 4: Domain adapter interface and rule-based task recommender.
- Milestone 5: E-commerce adapter and Olist dataset acquisition.
- Milestone 6: Exploratory Data Analysis and reusable reports.

### Git checkpoints

- `d4d8bf8` — established MarketMind development constitution.
- `91cd314` — revised constitution for multi-domain platform.
- `619d4e2` — Structured the folders and files.
- `1a38557` — added task remainder.
- `90a5624` — added ecommerce adapter.
- `ed38406` — added exploratory data analysis and reusable reports.
- `41c53f6` — added reproducible cleaning and leakage-safe feature engineering.

### Milestone 7 completed

Data cleaning and preprocessing were made reproducible. `src/data/cleaner.py` now supports text trimming, blank-to-null conversion, numeric coercion, date parsing, empty-row removal, required-column validation, and detailed cleaning reports. Olist-specific rules were added in `src/domains/ecommerce/cleaning.py`, including an `is_valid_purchase` flag that preserves canceled and unavailable orders for churn labeling.

### Milestone 8 completed

Feature engineering was split into generic builders and Olist-specific feature definitions. `src/features/builders.py` provides time-window filtering, grouping, recency, lag, rolling, and calendar primitives. `src/domains/ecommerce/features.py` builds RFM features, churn datasets with the fixed 180-day windows, daily revenue series, and past-only forecasting features. Churn window changes are rejected.

### Milestones 9–12 completed

Shared model infrastructure was added in `src/core/artifacts.py` and `src/models/evaluation.py`. Artifacts remain local-only.

- Segmentation uses standardized KMeans on RFM features. The target is an unsupervised cluster assignment, validation is unsupervised, and metrics are silhouette plus cluster sizes. Limitations: KMeans assumes roughly spherical clusters, the selected `k` is a modeling choice, and RFM is a behavioral proxy rather than a declared customer-value label.
- Churn prediction uses class-weighted logistic regression. Features are observation-window RFM and tenure values; the target is the approved 180-day inactivity label. Validation splits by snapshot date so future snapshots are held out. Metrics are ROC-AUC, PR-AUC, precision, recall, and F1. Limitations: inactivity is not contractual churn, competitor purchases are unobservable, and `customer_unique_id` is an imperfect person identifier.
- Sales forecasting uses Ridge regression on past-only lag, rolling-mean, and calendar features. The target is daily revenue from valid order items. Validation is strictly chronological and compared with a lag-1 persistence baseline. Metrics are MAE, RMSE, and MAPE. Limitations: the model is univariate, missing days are filled with zero, and holidays or promotions are not modeled.
- Review sentiment uses TF-IDF unigrams/bigrams plus logistic regression. The target is a binary label derived from review scores of 4 or 5 as positive. Validation is stratified random, matching the adapter evaluation rule. Metrics are F1, precision, recall, accuracy, ROC-AUC, and PR-AUC. Limitations: labels are rating-derived, sarcasm and domain-specific phrasing may be misread, and transformers are intentionally not used.

No real-data model results are reported here yet; integration execution is planned for Milestone 16. No metrics have been fabricated.

### Milestone 13 completed

The banking adapter contract was implemented in `src/domains/banking/adapter.py` and documented in `docs/DOMAIN_ADAPTERS.md`. It detects canonical and alias schemas, recommends fraud, anomaly, and category tasks with `execution_allowed=False`, declares banking features, and states the execution boundary. No banking dataset was acquired or generated, and no banking model was executed.

### Milestone 14 completed

Grounded interpretation was implemented without activating any external service. `src/genai/prompts.py` builds prompts from artifact JSON only. `src/genai/interpreter.py` provides a deterministic artifact-only fallback, accepts an optional provider callable, and rejects provider responses that contain numeric values absent from the artifact context.

Data flow: artifact JSON files → context mapping → strict prompt → optional provider response → numeric grounding validation → interpretation text.

Prompt construction: the prompt contains the task name, a JSON serialization of supplied metrics, and explicit instructions not to invent results or use external knowledge.

API usage: no provider is configured, no key is required, and no external service was contacted. Selecting a provider or configuring credentials remains a separate owner decision.

Limitations: numeric validation cannot detect every unsupported textual claim, so any future provider must still be reviewed as an untrusted summarizer. Generated interpretation must not be treated as a new source of metrics.

### Milestone 15 completed

The interactive dashboard was implemented in `src/dashboard/`. `src/core/steps.py` registers generic `profile`, `eda_report`, and `clean` steps. `src/dashboard/workflow.py` contains pure helpers for profiling uploads, running the rule-based recommender, building approved specs, cleaning uploaded tables, and dispatching approved e-commerce tasks. `src/dashboard/app.py` handles Streamlit upload, profile display, recommendations, approval, pipeline execution, model execution, and safe artifact display. No business rules were placed in the UI module.

Feature-column constants for the dashboard were added to `src/domains/ecommerce/features.py`.

### Milestone 16 completed

Integration was added in `src/core/application.py`. `run_full_workflow()` loads the eight approved Olist CSV files, cleans them through domain rules, profiles the cleaned tables, computes recommendations, runs EDA, trains all four approved models, saves local artifacts, and generates grounded interpretations from saved metrics.

The full suite reported `121 passed, 1 warning`. The warning comes from the external `anyio` pytest plugin and is not caused by MarketMind code.

The real Olist integration run produced these actual metrics:

- Segmentation: KMeans, 3 clusters, silhouette `0.7191`, cluster sizes `2922 / 89200 / 2861`.
- Churn: ROC-AUC `0.5771`, PR-AUC `0.9900`, F1 `0.8524`, precision `0.9892`, recall `0.7488`, snapshot-based split.
- Forecasting: model MAE `5470.36`, RMSE `6755.48`, MAPE `46.89%`; lag-1 baseline MAE `6288.12`, RMSE `8064.85`, MAPE `24.82%`; chronological split.
- Review sentiment: F1 `0.9134`, precision `0.9422`, recall `0.8862`, ROC-AUC `0.9460`, PR-AUC `0.9660`.

The forecasting baseline has lower MAPE because low-volume or zero-revenue days amplify percentage errors; MAE and RMSE favor the Ridge model. No result was fabricated.

### Milestone 17 completed

Final documentation was completed in `README.md`, `docs/ARCHITECTURE.md`, `docs/EXECUTION_FLOW.md`, this development log, `docs/MILESTONES.md`, and `docs/DOMAIN_ADAPTERS.md`.

### Verification status

Implementation and testing are complete at `121 passed, 1 warning`. Milestones 9–17 remain uncommitted locally and await explicit owner confirmation at the next Git checkpoint.
