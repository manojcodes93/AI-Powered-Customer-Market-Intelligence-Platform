# Domain Adapter Contracts

Domain adapters are the only place where domain-specific column names and business rules belong. Generic modules in `src/core/` and `src/data/` must operate on profiles, tables, and pipeline specifications without knowing whether the data is e-commerce or banking.

This document is the contract reference. The common interface is implemented in `src/domains/base.py`; registries, the rule-based recommender, and the approval-gated pipeline runner are implemented in `src/core/`. Detailed domain implementations are complete; their status is recorded in the e-commerce and banking sections below.

## Common adapter contract

Each adapter must define:

- `name`: stable domain identifier.
- `detect(profile)`: determines whether an uploaded dataset matches the domain.
- `recommend_tasks(profile)`: returns rule-based task candidates with required columns, optional columns, expected metrics, and missing requirements.
- `build_feature_specs(profile)`: declares feature definitions using generic feature primitives.
- `evaluation_rules`: maps each task to split strategy and metrics.
- `execution_boundary`: states what may and may not be executed.

The recommender must remain rule-based. It must not behave as an AutoML system or autonomous agent.

## E-commerce adapter

Status: implemented in Milestone 5; cleaning rules added in Milestone 7; model tasks are implemented in Milestones 9–12.

### Expected data contract

Downloaded files in `data/raw/olist/` with observed row counts:

| File | Rows | Key columns |
|---|---:|---|
| `olist_customers_dataset.csv` | 99,441 | `customer_id`, `customer_unique_id`, `customer_zip_code_prefix`, `customer_city`, `customer_state` |
| `olist_orders_dataset.csv` | 99,441 | `order_id`, `customer_id`, `order_status`, `order_purchase_timestamp`, delivery timestamps |
| `olist_order_items_dataset.csv` | 112,650 | `order_id`, `order_item_id`, `product_id`, `seller_id`, `price`, `freight_value` |
| `olist_order_payments_dataset.csv` | 103,886 | `order_id`, `payment_sequential`, `payment_type`, `payment_installments`, `payment_value` |
| `olist_order_reviews_dataset.csv` | 99,224 | `review_id`, `order_id`, `review_score`, `review_comment_title`, `review_comment_message`, review timestamps |
| `olist_products_dataset.csv` | 32,951 | `product_id`, `product_category_name`, product dimensions |
| `olist_sellers_dataset.csv` | 3,095 | `seller_id`, `seller_zip_code_prefix`, `seller_city`, `seller_state` |
| `product_category_name_translation.csv` | 71 | `product_category_name`, `product_category_name_english` |

`olist_geolocation_dataset.csv` is deferred and not part of the initial contract. The generic `merge_profiles` helper combines per-table profiles into one union profile for multi-table rule evaluation.

### Cleaning rules

Implemented in `src/domains/ecommerce/cleaning.py` using generic operations from `src/data/cleaner.py`.

- Orders parse all known timestamp fields and require `order_id` plus a valid `order_purchase_timestamp`.
- Canceled and unavailable orders are retained because they are required by the approved churn label definition.
- `is_valid_purchase` flags orders whose status is present and not `canceled` or `unavailable`; status comparison is case-insensitive and whitespace-tolerant.
- Order items coerce `price` and `freight_value` to numeric values and require `order_id`, `product_id`, and a valid `price`.
- Payments coerce `payment_value` to numeric and require `order_id`.
- Reviews parse review timestamps and require `review_id`.
- All other tables use generic cleaning only.

### Task recommendations

- Segmentation when `customer_unique_id`, `order_id`, `order_purchase_timestamp`, and `price` are present.
- Churn when `customer_unique_id`, `order_id`, `order_purchase_timestamp`, and `order_status` are present.
- Forecasting when `order_id`, `order_purchase_timestamp`, and `price` are present.
- Review sentiment when `review_comment_message` and `review_score` are present.

### Feature definitions

- `recency_days`, `frequency_orders`, `monetary_value`, and `average_order_value` for segmentation, computed from valid orders only. `average_order_value` is customer monetary value divided by distinct valid order count.
- `churn_label` from a 180-day observation window ending at a snapshot and a fully observable 180-day prediction window; canceled and unavailable orders are excluded; features use only observation-window activity. Panel snapshots are spaced by at least the 180-day prediction horizon.
- `daily_revenue` from dated valid order item prices, with missing dates filled as zero; forecast metrics report zero-target rows.
- Past-only `lag_1`, `lag_7`, rolling means, and calendar fields for forecasting. The approved one-step daily horizon is recorded as `horizon_days: 1`.
- `review_text_tfidf` from deduplicated normalized review text with a classical classifier. Sentiment labels are rating-derived positive-review labels, not independently validated sentiment.

Feature primitives are generic in `src/features/builders.py`; Olist meanings, windows, and defaults live in `src/domains/ecommerce/features.py`.

### Evaluation rules

- Segmentation is unsupervised and reports silhouette plus cluster sizes.
- Churn uses 180-day windows and non-overlapping time-based validation with ROC-AUC, PR-AUC, prevalence baseline, precision, and recall.
- Forecasting uses date-boundary chronological one-step validation with MAE, RMSE, MAPE row accounting, and a lag-1 persistence baseline.
- Review sentiment reports F1, precision, recall, accuracy, positive rates, and PR-AUC baseline on deduplicated text splits.

These are saved artifact metrics. Adapter-declared rule metrics are a shorter recommendation-time summary and may omit context fields such as prevalence, zero-row counts, and split metadata.

Implemented model modules:
- `src/models/segmentation.py`: KMeans on standardized RFM features.
- `src/models/churn.py`: class-weighted logistic regression with snapshot-based time validation.
- `src/models/forecasting.py`: Ridge with lag-1 persistence baseline and chronological validation.
- `src/models/nlp.py`: TF-IDF plus logistic regression on rating-derived sentiment labels.

Actual Olist validation after audit remediation: segmentation silhouette `0.7192`; churn ROC-AUC `0.5809`, PR-AUC `0.9897` against baseline `0.9871`, F1 `0.7730`; forecasting MAE `5471.07`, RMSE `6757.47`, MAPE `46.92%` versus persistence MAPE `24.82%`; review sentiment F1 `0.9063` against positive-rate baseline `0.6144`. Churn is limited by severe inactivity imbalance; forecasting is better on absolute error but worse on relative error; sentiment labels are rating-derived. Historical pre-audit metrics are superseded.

### Execution boundary

Olist is the active execution domain for the MVP. Geolocation is deferred. Only approved pipeline specs may run. No fake data may be generated. Generated data and artifacts remain local-only.

## Banking adapter

Status: contract, documentation, and adapter implemented in Milestone 13. ML execution remains deferred.

Canonical implementation: `src/domains/banking/adapter.py`. Supported aliases include `account_id`/`customer_id` for entity, `transaction_timestamp`/`transaction_date` for time, `transaction_amount` for amount, and `is_fraud` for labels. Every recommended task carries `execution_allowed=False`.

### Schema requirements

Minimum required fields for any banking execution:

- transaction id.
- entity id, such as account or customer identifier.
- timestamp.
- amount.

Strongly recommended fields:

- merchant or counterparty category.
- channel or device type.
- region or location category.
- currency.
- fraud or legitimate label for supervised fraud detection.

If no reliable label is present, supervised fraud detection must not be executed.

### Task recommendations

- Supervised fraud classification when a trustworthy label exists.
- Transaction anomaly detection when no label exists.
- Transaction category classification when a category label exists.

### Feature definitions

- Amount scale and deviation features.
- Velocity features per entity over fixed windows.
- Category, channel, and location frequency features.
- Time-of-day and day-of-week features.
- Entity-level historical aggregates computed before the prediction cutoff.

### Evaluation rules

- Fraud and imbalanced classification tasks must report PR-AUC, precision, recall, and F1.
- Accuracy alone is insufficient.
- Any temporal task must use time-aware splits where applicable.
- Baseline comparisons are required.

### Execution boundary

- No fake, synthetic, or assumed banking data may be generated for model execution.
- No banking model may be trained until a real anonymized dataset is supplied and approved.
- No names, account numbers, card numbers, credentials, or other sensitive identifiers may be committed.
- The adapter must still document schema, tasks, features, metrics, and boundaries while execution is deferred.

## Core versus adapter responsibilities

| Concern | Generic core | Domain adapter |
|---|---|---|
| Column detection | Structural profile only | Semantic interpretation of names and values |
| Validation | File-level and type-level checks | Required domain fields and business rules |
| Feature primitives | Aggregation, windowing, encoding primitives | Feature meanings and allowed combinations |
| Task catalogue | Registry and pipeline execution | Candidate tasks and domain thresholds |
| Evaluation | Metric computation and split helpers | Which metric and split strategy apply |
| Privacy | Git-ignore and safe artifact handling | Domain-specific sensitivity rules |
