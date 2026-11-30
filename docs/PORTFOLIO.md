# MarketMind Portfolio Guide

This guide contains resume-ready wording, project highlights, and interview preparation material based only on the implemented application and validated results.

## Resume project description

**MarketMind — Domain-Aware Data Intelligence Platform**

Built a local Python platform that ingests approved Olist e-commerce CSV data, profiles and validates it, recommends analytical tasks through domain adapters, and executes four governed ML workflows: RFM segmentation, inactivity churn prediction, daily revenue forecasting, and rating-derived review classification. Designed layered architecture with generic core/data modules, Olist and banking adapters, leakage-aware feature builders, time-based evaluation, baseline reporting, artifact persistence, deterministic artifact-grounded interpretation, and a Streamlit dashboard with approval controls and responsive result previews. Validated the full workflow on 99,441 Olist orders and documented both useful signals and important model limitations.

## Five strong project highlights

1. **Layered, domain-aware architecture** — separated generic ingestion, profiling, pipelines, and artifacts from Olist-specific rules and a contract-only banking adapter.
2. **Governed execution** — rule-based task recommendations, approved pipeline specs, explicit dashboard approval, and execution-boundary checks prevent silent or unapproved model runs.
3. **Leakage-aware ML workflows** — 180-day churn snapshot panels with overlap rejection, past-only forecasting features with chronological splitting, and deduplicated text splits.
4. **Honest evaluation** — PR-AUC baseline for imbalanced churn, lag-1 persistence baseline for forecasting, MAPE row accounting, and explicit discussion of weak or mixed results.
5. **Showcase-ready application** — Streamlit dashboard with upload validation, tabs, metric cards, artifact discovery, 1,000-row previews, and grounded interpretations from saved outputs.

## Architecture explanation

MarketMind uses four main layers:

- **Core/data:** CSV loading, structural validation, generic cleaning, profiling, registries, recommendation rules, approved pipeline execution, and artifact helpers.
- **Domains:** Olist adapters own detection rules, cleaning semantics, feature definitions, task recommendations, and task execution. Banking is documented and disabled for execution.
- **Models/GenAI:** approved algorithms train on domain-built features, save metrics and predictions, and interpretations are generated only from those files.
- **Dashboard:** Streamlit handles upload, profile display, executable task recommendations, approval, run controls, metric cards, previews, and artifact discovery.

Full batch execution starts in `src/core/application.py`. Single-task dashboard execution passes through `src/dashboard/workflow.py` into `src/domains/ecommerce/tasks.py`. This keeps business logic out of the UI.

## Major technical decisions

### Why layered adapters?

Generic data code must work across domains. Keeping Olist column names and business rules in `src/domains/ecommerce/` allows a banking adapter to exist without contaminating shared profiling or cleaning modules.

### Why explicit approval?

The project requirement forbids AutoML-style silent execution. The pipeline runner rejects unapproved specs, and `run_task()` requires `approved=True`, so execution is gated at both workflow and domain layers.

### Why time-based validation?

Churn and forecasting are temporal problems. Random splits could leak future behavior into training. Churn uses 180-day-spaced snapshots with an overlap guard; forecasting uses a chronological date-boundary split.

### Why deterministic GenAI fallback?

No external provider or API key was approved. The interpreter builds prompts from saved artifact paths and metrics and returns a deterministic summary when no provider is injected, avoiding invented results.

## Model evaluation explanations

### Segmentation

KMeans was used on standardized RFM features because it is an approved unsupervised algorithm suitable for behavioral grouping. Silhouette `0.7192` indicates structural separation, but there is no ground truth, so clusters are campaign hypotheses rather than validated segments.

### Churn

Churn is inactivity-based: no valid purchase in the 180-day prediction window. The positive rate is `0.9871`, so PR-AUC `0.9897` is only `0.0026` above baseline, and ROC-AUC `0.5809` is weak. The always-positive baseline gets F1 `0.9935`. Practical use is limited to a conservative high-confidence shortlist.

### Forecasting

Ridge improved MAE from `6288.12` to `5471.07` and RMSE from `8064.85` to `6757.47` versus lag-1 persistence, but MAPE worsened from `24.82%` to `46.92%`. The lowest revenue quartile had Ridge MAPE `141.04%`. This is a strong example of why one metric is not enough.

### Sentiment

TF-IDF plus logistic regression reached F1 `0.9063` against a positive-rate baseline of `0.6144`. The label is rating-derived, not independently annotated sentiment. Exact normalized duplicates were removed, but near-duplicates and temporal drift remain limitations.

## Likely interview questions

### Architecture and engineering

1. **How is MarketMind structured?**

   Generic core/data layers, domain adapters, models, GenAI, dashboard, and tests. Domain-specific rules stay in adapters.

2. **How do you prevent unapproved execution?**

   `PipelineSpec.approved` gates generic pipelines, and `run_task()` requires `approved=True`. The dashboard checkbox passes approval into the domain layer.

3. **How are artifacts organized?**

   Each task writes metrics and predictions under `artifacts/<task>/`; interpretations are saved in the same directory and generated from those artifacts.

4. **Why is the dashboard preview limited?**

   Full tables can contain tens of thousands of rows. The dashboard shows 1,000 rows and points to full artifacts, which keeps the UI responsive.

5. **How do you keep the app local and safe?**

   Datasets, artifacts, caches, and `.env` are Git-ignored. No external service is contacted by default.

### ML evaluation

6. **Why is churn PR-AUC high but the model weak?**

   The positive rate is 98.71%. PR-AUC `0.9897` is only slightly above the no-skill baseline `0.9871`; ROC-AUC `0.5809` and accuracy `0.6324` show weak discrimination.

7. **What baseline did you use for forecasting?**

   Lag-1 persistence. Ridge wins on MAE/RMSE but loses on MAPE, especially for low-revenue days.

8. **How did you avoid forecasting leakage?**

   Lag/rolling features use earlier values, and the split is chronological with no shuffling.

9. **How did you avoid churn leakage?**

   Features use only the observation window, labels use the following prediction window, snapshots are 180 days apart, and overlapping train label windows are rejected.

10. **Is sentiment truly sentiment analysis?**

   It is rating-derived positive-review classification. It is not independently validated sentiment annotation.

### Limitations and trade-offs

11. **What is the biggest churn limitation?**

    96.96% of valid customers made one purchase, so inactivity churn is pervasive and hard to model meaningfully. Competitor purchases are also unobservable.

12. **Why not use XGBoost or transformers?**

    They were not needed for the approved demonstrable scope. The project emphasizes meaningful, explainable use of approved algorithms over forcing technology.

13. **What would you improve next?**

    Calibrated churn baselines, better low-revenue forecasting treatment, temporal sentiment validation, and optional provider integration only after explicit approval.

14. **How would you explain the project in 30 seconds?**

    MarketMind is a governed local analytics platform that turns Olist CSVs into profiles, recommendations, four evaluated ML workflows, and artifact-grounded interpretations through a Streamlit dashboard, with careful attention to baselines and leakage.

15. **What result are you proudest of?**

    The honest evaluation layer: discovering that a high churn PR-AUC was a prevalence artifact and documenting it instead of presenting it as success.
