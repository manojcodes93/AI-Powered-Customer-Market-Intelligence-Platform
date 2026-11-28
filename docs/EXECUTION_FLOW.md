# MarketMind Execution Flow

The application follows this sequence:

1. **Load** CSV files from `data/raw/` with `src/data/loader.py`.
2. **Validate** table structure with `src/data/validator.py`.
3. **Profile** columns generically with `src/core/profiling.py`.
4. **Detect domain** using adapters in `src/domains/`.
5. **Recommend tasks** with `src/core/recommender.py` and adapter rules.
6. **Approve a pipeline spec** before execution. `src/core/pipeline.py` refuses unapproved specs.
7. **Run registered steps** through `src/core/registry.py`.
8. **Explore** data with `src/analysis/eda.py` and generate Plotly reports with `src/analysis/reports.py`.
9. **Clean** data reproducibly with `src/data/cleaner.py`.
10. **Engineer features** with shared builders in `src/features/` and domain rules in `src/domains/ecommerce/features.py`.
11. **Train and evaluate models** with approved implementations in `src/models/`.
12. **Interpret results** only from generated metrics and artifacts through `src/genai/`.
13. **Display results** through `src/dashboard/app.py`.

## Critical Boundaries

- Forecasting uses time-based validation only.
- Churn uses `customer_unique_id`, a 180-day observation window, and a 180-day prediction window.
- Canceled and unavailable Olist orders are excluded from valid churn activity.
- Banking ML execution is deferred until a real anonymized dataset is supplied and approved.
- No fake or synthetic data may be generated for model execution.
- Raw data, processed data, and artifacts stay local and are Git-ignored.
