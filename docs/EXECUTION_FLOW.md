# MarketMind Execution Flow

The application follows this sequence:

1. **Load** CSV files from `data/raw/` with `src/data/loader.py`.
2. **Validate** table structure with `src/data/validator.py`.
3. **Profile** columns generically with `src/core/profiling.py`.
4. **Detect domain** using adapters in `src/domains/`.
5. **Recommend executable tasks** with `src/core/recommender.py`, adapter rules, and execution-boundary filters.
6. **Approve a pipeline spec** before execution. `src/core/pipeline.py` refuses unapproved specs.
7. **Run registered steps** through `src/core/registry.py`. Dashboard-selected model tasks require explicit approval at `src/domains/ecommerce/tasks.py` before execution.
8. **Explore** data with `src/analysis/eda.py` and generate Plotly reports with `src/analysis/reports.py`.
9. **Clean** data reproducibly with `src/data/cleaner.py`.
10. **Engineer features** with shared builders in `src/features/` and domain rules in `src/domains/ecommerce/features.py`.
11. **Train and evaluate models** with approved implementations in `src/models/`.
12. **Interpret results** only from generated metrics and artifacts through `src/genai/`.
13. **Display results** through `src/dashboard/app.py`.

## End-to-end entry points

- Full local workflow: `python -c "from src.core.application import run_full_workflow; run_full_workflow()"` loads eight Olist CSV files from `data/raw/olist/` and writes metrics, predictions, reports, and interpretations under `artifacts/`.
- Dashboard: `streamlit run src/dashboard/app.py` validates uploaded CSV files, profiles them, displays executable recommendations, requires explicit approval before execution, delegates model tasks to `src/domains/ecommerce/tasks.py`, and shows generated metrics, grounded interpretations, 1,000-row result previews, and saved artifacts.
- Tests: `python -m pytest -q` runs the full suite, including end-to-end integration coverage.

## Critical Boundaries

- Forecasting uses time-based validation only.
- Churn uses `customer_unique_id`, a 180-day observation window, and a 180-day prediction window; validation snapshots are spaced by at least 180 days and overlapping label windows are rejected.
- Canceled and unavailable Olist orders are excluded from valid churn activity.
- Banking ML execution is deferred until a real anonymized dataset is supplied and approved.
- No fake or synthetic data may be generated for model execution.
- Raw data, processed data, and artifacts stay local and are Git-ignored.
