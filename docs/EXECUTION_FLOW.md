# MarketMind Execution Flow

> **Status:** This describes the implemented dataset-agnostic flow. Locally generated synthetic datasets validated the end-to-end mechanics on 2026-11-30; integration validation with real datasets is still pending. No live Groq call has been made or claimed.

MarketMind follows this canonical sequence:

```text
Upload → Validation → Schema/Role Inference → Quality Assessment → Safe Cleaning
→ Approved Destructive Cleaning → Role Confirmation → EDA → Findings
→ Compatibility → Approval → Predefined Execution → Results/Exports
```

No model trains merely because a dataset was uploaded or cleaned.

## 1. Actual dashboard call chain

The Streamlit entry point is `src/dashboard/app.py`.

1. The sidebar creates one `DatasetManager()` in `st.session_state` and shows `st.file_uploader("Upload one CSV or XLSX dataset", type=["csv", "xlsx"], accept_multiple_files=False)`.
2. A new upload clears the registry/session (`manager.registry.clear()`, `manager.session = None`) and calls `manager.ingest(uploaded)` followed by `manager.clean()`. Only safe cleaning runs here.
3. `DatasetManager.ingest()` calls `load_table()`, `validate_dataframe()`, `DatasetRegistry.add()`, `infer_schema()`, `assess_quality()`, and `build_cleaning_plan()`.
4. `DatasetManager.clean()` calls `apply_cleaning_plan(approved_actions=...)`, re-infers schema/quality, records before/after results, and resets confirmed roles and EDA.
5. `1. Data & Quality` shows schema, role suggestions, cleaning reports, and destructive-action approval. Selecting actions and clicking **Apply approved destructive cleaning** calls `manager.clean(approved_actions=set(selected_actions))`.
6. **Confirm roles** calls `manager.confirm_roles(target=..., features=..., datetime_column=..., text_columns=...)`, which calls `confirm_roles()` in `src/data/roles.py`. Inferred values remain suggestions until this step.
7. `2. Explore & Understand` runs `manager.analyze()` on demand or when EDA already exists. `DatasetManager.analyze()` calls `run_eda()` from `src/analysis/dataset_eda.py`; plots come from `src/analysis/visualizations.py`.
8. `3. Applications & Results` calls `rank_applications(session.frame, schema=..., quality=..., roles=...)`. It displays status, score, reasons, missing items, and confirmation needs.
9. After the user checks approval boxes, **Run selected application** calls `execute_application(selected_id, session.frame, session.confirmed_roles, approval, compatibility=selected_result)`.
10. `Grounded Assistant` builds `manager.context()`, adds `compatibility_dicts`, and calls `GenAIService.ask(question, context, compatibility_results=..., finding=..., allow_live=...)`.
11. Exports are written through `src/core/exports.py` and `src/core/artifacts.py`, then exposed as Streamlit download buttons.

## 2. Upload and validation

```mermaid
sequenceDiagram
    participant U as User
    participant D as Streamlit dashboard
    participant M as DatasetManager
    participant I as src/data/ingestion.py
    participant V as src/data/validator.py
    participant R as DatasetRegistry

    U->>D: Upload one CSV or XLSX file
    D->>M: manager.ingest(uploaded)
    M->>I: load_table(source, name=...)
    I-->>M: LoadedTable(name, frame, source_type, suffix)
    M->>V: validate_dataframe(frame, name=...)
    V-->>M: ValidationResult(is_valid, errors, warnings)
    M->>R: add(frame, metadata={"suffix": suffix})
    R-->>M: DatasetRecord with preserved original_frame
    M->>M: infer_schema → assess_quality → build_cleaning_plan
    M-->>D: DatasetSession
```

`load_table()` accepts paths and uploaded file-like objects, reads CSV with `utf-8-sig`/`latin-1` fallback, reads XLSX with `openpyxl`, and rejects unsupported suffixes. Validation is generic: no rows, no columns, duplicate column names, required columns when explicitly passed, and all-null warnings.

SQLite persistence is available programmatically through `DatasetManager.persist_dataset()` and `load_persisted()`, using `src/data/storage.py` and `data/processed/marketmind.db`. The dashboard does not call persistence automatically.

## 3. Schema, roles, and quality

- `infer_schema()` computes logical types (`numeric`, `datetime`, `boolean`, `categorical`, `text`, `unknown`), evidence strings, original-name mapping, and role suggestions.
- `infer_roles()` uses deterministic name/value heuristics for `identifier`, `target`, `feature`, `datetime`, `text`, and `unknown`; it produces ranked target/feature/datetime/text candidates.
- `confirm_roles()` applies explicit owner choices and removes the target from the selected features.
- `assess_quality()` computes missing cells, missing percentage, duplicate rows, per-column issues, numeric 1.5×IQR outlier counts, and a deterministic `quality_score`.

## 4. Cleaning boundary

```text
upload → manager.clean() with no approvals → safe actions applied
       → dashboard shows skipped destructive actions
       → user selects actions → manager.clean(approved_actions={...})
       → compare_quality() before/after report → re-infer schema/quality
```

Implemented safe actions: `normalize_column_names`, `trim_strings`, `blank_strings_to_null`, `parse_datetime`, `coerce_numeric`, `drop_empty_rows`, `drop_all_null_columns`.

Implemented approval-gated actions: `drop_duplicate_rows`, `drop_columns`, `impute_missing`, `remove_outliers`.

The original frame is preserved in `DatasetRecord.original_frame`. Cleaning approval is separate from application approval. See `docs/CLEANING_POLICY.md`.

## 5. EDA and deterministic findings

`run_eda()` returns an `EDAResult` containing:

- dataset summary and column groups;
- numeric summary (`count`, `null_count`, mean, std, min, quartiles, max, skew);
- categorical summary (`unique_count`, `null_count`, `top_values`);
- Pearson correlation matrix for numeric columns;
- 1.5×IQR outlier values;
- first-half/second-half trends for datetime-plus-numeric pairs;
- deterministic `Finding` objects with ids, categories, statements, evidence, and severity;
- Plotly JSON figures for up to five numeric distributions, five categorical counts, and five trend pairs.

`build_findings()` can regenerate findings from an existing `EDAResult`. Findings are computed locally and do not require Groq.

## 6. Compatibility and approval gates

```mermaid
sequenceDiagram
    participant U as User
    participant D as Dashboard
    participant C as compatibility.py
    participant E as executor.py

    D->>C: rank_applications(frame, schema, quality, roles)
    C-->>D: CompatibilityResult(status, score, reasons, missing, needs_confirmation)
    U->>D: Select application and check approval boxes
    D->>E: execute_application(id, frame, roles, approval, compatibility=...)
    E-->>D: ExecutionResult(status, metrics, artifacts, messages)
```

`score_compatibility()` applies hard gates for row count, numeric/text columns, target, binary target, parseable datetime, and feature columns. It then returns:

| Status | Meaning in code |
|---|---|
| `ready` | Gates pass and score ≥ 0.75. |
| `limited` | Gates pass but score is below 0.75. |
| `needs_information` | Gates pass but required confirmations are missing; score is 0.6. |
| `unsupported` | At least one hard gate failed; score is capped at 0.2 and execution is blocked. |

`execute_application()` enforces, in order: compatibility must be `ready` or `limited`; non-automatic applications require `application_approved`; model-based applications require `model_training_approved`; target-based applications require `target_confirmed`, `features_confirmed`, and confirmed roles; feature-based applications require `features_confirmed` and roles; forecasting requires a confirmed parseable datetime; text applications require confirmed text columns. Failures return `ExecutionStatus.BLOCKED` without training.

## 7. Execution and evaluation

- Automatic applications produce aggregate-only metrics and artifacts.
- Classification/churn use logistic regression with a deterministic 75/25 split; binary results include PR-AUC and majority-class baseline.
- Regression uses linear regression with a mean-baseline MAE.
- Segmentation uses KMeans on confirmed numeric features; silhouette is reported only when valid.
- Anomaly detection uses IsolationForest on confirmed numeric features.
- Forecasting aggregates to a confirmed period (`D`, `W`, `M`, or `H`), sorts chronologically, uses an 80/20 time split, and compares against a last-value naive baseline. Random splits are never used.
- Text classification/sentiment use TF-IDF plus logistic regression; theme discovery uses TF-IDF plus KMeans and is labeled exploratory.
- Execution results are saved under `artifacts/<dataset_id>/<application_id>_result.json` by the dashboard.

## 8. GenAI and exports

`GenAIService.ask()` prepares deterministic fallback first. If `allow_live=False`, fallback is returned immediately. If `allow_live=True`, `sanitize_context()` removes known raw-row keys, prompts request only computed context, `parse_model_json()` validates structure, and `validate_grounding()` rejects unsupported column-like tokens and numbers. Any failure returns fallback with a rejection warning.

Exports available in the dashboard:

- EDA JSON (`eda_results.json`)
- Numeric summary CSV (`numeric_summary.csv`)
- Application result JSON (`application_result.json`)
- Session context JSON (`session_context.json`)
- HTML report (`marketmind_report.html`)

Programmatic helpers live in `src/core/exports.py`. All outputs are local artifacts and contain computed values only.

## 9. Approval boundaries

| Boundary | Required before proceeding |
|---|---|
| Destructive cleaning | Explicit selection of specific action names in the dashboard. |
| Application execution | Compatibility `ready`/`limited` plus explicit application approval for non-automatic applications. |
| Model training | Explicit `model_training_approved`; checked separately for every model-based application. |
| Supervised target | `target_confirmed` plus a confirmed target in roles. |
| Relevant features | `features_confirmed` plus confirmed feature roles. |
| Forecasting | Confirmed parseable datetime and confirmed numeric target; chronological validation only. |
| Groq live call | `allow_live=True`, usable environment configuration, optional approved model match, SDK availability, and grounding validation. Default is fallback. |
| Git push | Major checkpoint report and explicit owner confirmation. |

## 10. Status

The functions and UI steps above are implemented. `scripts/generate_synthetic_datasets.py` exercises the full sequence on 24 locally generated CSV/XLSX files through `src/core/integration.py`; the completed run reported 0 issues across 384 application execution records. Integration validation with real datasets is pending owner-supplied or explicitly approved data; no real-world performance result is asserted here.
