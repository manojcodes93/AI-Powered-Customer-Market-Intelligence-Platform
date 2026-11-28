# Domain Adapter Contracts

Domain adapters are the only place where domain-specific column names and business rules belong. Generic modules in `src/core/` and `src/data/` must operate on profiles, tables, and pipeline specifications without knowing whether the data is e-commerce or banking.

This document is the contract reference. The common interface is implemented in `src/domains/base.py`; registries, the rule-based recommender, and the approval-gated pipeline runner are implemented in `src/core/`. Detailed domain implementations are completed in later milestones.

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

Status: detailed implementation in Milestone 5; model tasks in Milestones 9–12.

### Expected data contract

Primary files from the approved Olist source:

- customers: customer identity and location.
- orders: order identity, status, and timestamps.
- order items: product, seller, price, and freight.
- payments: payment type, installments, and value.
- reviews: review score and comment text.
- products: product category and attributes.
- sellers: seller identity and location.
- category translation: Portuguese to English category labels.

`olist_geolocation_dataset.csv` is deferred and not part of the initial contract.

### Task recommendations

- Customer segmentation when entity id, timestamps, and monetary values are present.
- Churn prediction when customer identity and order history are present.
- Sales forecasting when a time series of orders or revenue can be aggregated.
- Review sentiment/NLP when review text and rating are present.

### Feature definitions

- RFM-style recency, frequency, and monetary features.
- Customer history aggregates before a cutoff.
- Time-aggregated sales features using lag-based inputs.
- Review text preprocessing using TF-IDF with a classical classifier.

### Evaluation rules

- Churn uses time-based windows, not random splits.
- Forecasting uses chronological validation, never random splits.
- NLP reports classification metrics and limitations.

### Execution boundary

Olist is the active execution domain for the MVP. Only approved pipeline specs may run. Generated data and artifacts remain local-only.

## Banking adapter

Status: contract and documentation in Milestone 13. ML execution is deferred.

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
