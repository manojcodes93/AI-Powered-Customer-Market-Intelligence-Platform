# MarketMind Execution Flow

MarketMind has two entry paths: a full local batch workflow and an interactive dashboard workflow. They share the same domains, feature builders, models, and artifact layer.

## Generic application lifecycle

```text
load → validate → profile → detect domain → recommend → approve
→ run registered steps → explore → clean → engineer features
→ train/evaluate → interpret → display
```

Validation is enforced for dashboard uploads in `src/data/validator.py`. The full local workflow assumes the approved files are already present and starts by cleaning them through the e-commerce adapter.

## Full local workflow

```mermaid
flowchart TD
    A[Eight approved Olist CSVs in data/raw/olist] --> B[src.data.loader.load_csv_directory]
    B --> C[src.domains.ecommerce.tasks.clean_tables]
    C --> D[src.core.profiling.profile_dataframe + merge_profiles]
    D --> E[src.core.registry + src.core.recommender]
    E --> F[src.analysis.reports.build_eda_report]
    F --> G[src.domains.ecommerce.features feature builders]
    G --> H1[src.models.segmentation]
    G --> H2[src.models.churn]
    G --> H3[src.models.forecasting]
    G --> H4[src.models.nlp]
    H1 --> I[artifacts/segmentation]
    H2 --> I[artifacts/churn]
    H3 --> I[artifacts/forecasting]
    H4 --> I[artifacts/review_sentiment]
    I --> J[src.genai.interpreter.interpret_artifacts]
    J --> K[artifacts/*/interpretation.json]
```

Actual order in `src/core/application.py`: clean → profile → recommend → EDA artifacts → segmentation → churn → forecasting → sentiment → grounded interpretations.

## Dashboard workflow

```mermaid
sequenceDiagram
    participant U as User
    participant D as Streamlit dashboard
    participant V as Data validator
    participant W as Dashboard workflow
    participant T as E-commerce task layer
    participant M as Model modules
    participant A as Artifacts + GenAI

    U->>D: Upload up to eight Olist CSVs
    D->>V: Validate each table
    V-->>D: Errors, warnings, validated frames
    D->>W: Build union profile and recommendations
    W-->>D: Executable task candidates
    U->>D: Approve and select task
    D->>T: run_task(task, frames, approved=True)
    T->>M: Build features, train, evaluate
    M-->>T: Metrics and predictions
    T->>A: Save metrics/predictions and interpretation
    A-->>D: Artifact paths and grounded interpretation
    D-->>U: Metric cards, raw JSON, preview, interpretation, artifacts
```

## End-to-end entry points

- Full local workflow:
  ```powershell
  python -c "from src.core.application import run_full_workflow; run_full_workflow()"
  ```
- Dashboard:
  ```powershell
  streamlit run src/dashboard/app.py
  ```
- Tests:
  ```powershell
  python -m pytest -q
  ```

Expected artifact directories:

```text
artifacts/eda/
artifacts/segmentation/
artifacts/churn/
artifacts/forecasting/
artifacts/review_sentiment/
```

## ML execution and evaluation

| Workflow | Features | Split | Metrics and comparison |
|---|---|---|---|
| Segmentation | RFM from valid orders | Unsupervised | Silhouette and cluster sizes |
| Churn | Observation-window RFM plus tenure | Three 180-day-spaced snapshots; train on first two, test on third | ROC-AUC, PR-AUC with prevalence baseline, precision, recall, F1, accuracy |
| Forecasting | Past lags, rolling mean, calendar fields | Chronological date-boundary, one-day horizon | MAE, RMSE, MAPE with row accounting, lag-1 persistence baseline |
| Review sentiment | TF-IDF over deduplicated review text | Stratified random after normalized-text deduplication | F1, precision, recall, accuracy, ROC-AUC, PR-AUC with positive-rate baseline |

## Critical boundaries

- Forecasting uses time-based validation only; random splits are prohibited.
- Churn uses `customer_unique_id`, a 180-day observation window, and a 180-day prediction window; validation snapshots are spaced by at least 180 days and overlapping label windows are rejected.
- Canceled and unavailable Olist orders are excluded from valid churn activity.
- Banking ML execution is deferred until a real anonymized dataset is supplied and approved.
- No fake or synthetic data may be generated for model execution.
- GenAI output is grounded strictly in saved artifacts and metrics.
- Raw data, processed data, and artifacts stay local and are Git-ignored.
