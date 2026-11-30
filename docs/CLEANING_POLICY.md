# MarketMind Cleaning Policy

> **Status:** This policy matches the implemented `CleaningAction` list and approval behavior in `src/data/cleaning.py`. Unit tests and owner-approved local synthetic integration datasets cover safe cleaning, approval-gated cleaning, and before/after quality comparison; no real-dataset cleaning validation is claimed.

MarketMind automatically performs only safe, predefined cleaning operations. Potentially destructive operations require separate explicit user approval. The original dataset is always preserved in memory in `DatasetRecord.original_frame`.

## 1. Core rules

- One active dataset at a time.
- No domain-specific columns, filenames, or business rules in generic cleaning.
- `DatasetRegistry.add()` keeps a deep copy as `original_frame`; `update_frame()` replaces only the working frame.
- Safe transformations may run automatically through `DatasetManager.clean()`.
- Destructive transformations are skipped unless their action name is passed in `approved_actions`.
- Cleaning approval is separate from application approval and model-training approval.
- No model trains merely because a dataset was uploaded or cleaned.
- Before/after reports contain computed quality changes only.

## 2. Implemented `CleaningAction` names

The `CleaningActionName` literal in `src/data/cleaning.py` contains exactly these eleven actions:

| Action | Safe? | Triggered when | Implemented behavior |
|---|---|---|---|
| `normalize_column_names` | Yes | A normalized name differs from the original. | Converts names to snake_case with collision suffixes; original-name mapping is stored in `changes["renamed_columns"]` and `SchemaResult.column_mapping`. |
| `trim_strings` | Yes | Object/string values have leading or trailing whitespace. | Strips strings and records `trimmed_cells`. |
| `blank_strings_to_null` | Yes | Blank or whitespace-only strings exist. | Replaces them with `pd.NA` and records `blank_to_null_cells`. |
| `parse_datetime` | Yes | Logical type is `datetime`, column is not datetime dtype, and ≥95% of sampled values parse. | Uses `pd.to_datetime(errors="coerce", format="mixed")`; records `parsed_date_columns`. |
| `coerce_numeric` | Yes | Logical type is `numeric`, column is not numeric dtype, and ≥95% of sampled values parse. | Uses `pd.to_numeric(errors="coerce")`; records `coerced_numeric_columns`. |
| `drop_empty_rows` | Yes | Rows are entirely null. | Removes them, resets the index, and records `dropped_empty_rows`. |
| `drop_all_null_columns` | Yes | Columns are entirely null. | Removes them and records `dropped_all_null_columns`. |
| `drop_duplicate_rows` | No | `frame.duplicated().sum() > 0`. | Removes exact duplicate rows only with approval; records `dropped_duplicate_rows`. |
| `drop_columns` | No | Columns have ≥50% missing values. | Drops the listed columns only with approval; records `dropped_columns`. |
| `impute_missing` | No | Any column has missing values. | Median for numeric, first mode or `"Unknown"` otherwise; records `imputed_columns`. |
| `remove_outliers` | No | Numeric quality columns have non-zero IQR outlier counts. | Removes rows outside 1.5×IQR bounds for listed columns; records `removed_outlier_rows`. |

`apply_safe_cleaning()` is a wrapper that calls `apply_cleaning_plan()` with no approved actions.

## 3. Approval boundary

```text
ingest → build_cleaning_plan → apply_cleaning_plan(approved_actions=set())
       → dashboard lists skipped destructive actions
       → user selects action names → DatasetManager.clean(approved_actions={...})
       → re-infer schema/quality → before/after report
```

A destructive action is applied only when its exact `action` string is present in `approved_actions`. Approval of one cleaning run does not persist past the next run. Cleaning approval never authorizes application execution or model training.

The dashboard exposes the destructive actions as a multiselect labeled **Approve specific destructive actions** and applies them through **Apply approved destructive cleaning**.

## 4. Before/after reports

`apply_cleaning_plan()` returns a `CleaningResult` with:

- `applied`: full action objects that ran;
- `skipped`: destructive actions that were not approved;
- `changes`: computed counts and mappings such as `renamed_columns`, `trimmed_cells`, `blank_to_null_cells`, `parsed_date_columns`, `coerced_numeric_columns`, `dropped_empty_rows`, `dropped_all_null_columns`, `dropped_duplicate_rows`, `dropped_columns`, `imputed_columns`, and `removed_outlier_rows`;
- `quality_comparison`: output of `compare_quality()` with rows/columns before and after, missing cells before and after, duplicate rows before and after, quality score before/after, and `quality_score_delta`.

`DatasetManager.clean()` also stores `quality_after`, refreshes schema and role suggestions, rebuilds the cleaning plan, clears `confirmed_roles`, and clears saved EDA.

## 5. Current limitations

- The current plan does not emit a separate “ambiguous type change” action. Type parsing is proposed as safe only when the parse ratio is at least 0.95; otherwise the value remains in quality findings.
- The dashboard shows the action reason but does not compute a separate expected quality-impact estimate before approval; the actual impact is computed after the action runs.
- No approval id or decision log is stored in `CleaningResult`.
- The dashboard does not write a separate raw file under `data/raw/` at upload time; original preservation is the in-memory `original_frame` in the registry.
- Reports must not be read as model-performance evidence.

## 6. Data preservation and storage

```text
DatasetRecord.original_frame  original uploaded frame, preserved in memory
DatasetRecord.frame           working frame updated by cleaning
data/processed/               optional SQLite persistence via DatasetManager.persist_dataset()
artifacts/                    reports and derived outputs; local-only
```

All data and artifact directories are Git-ignored. Private or sensitive datasets must not be committed. If a domain adapter adds stricter rules, those rules stay in `src/domains/` and never override generic preservation requirements.
