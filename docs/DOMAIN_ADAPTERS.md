# Legacy / Optional Domain Adapters

> **Status:** Olist and banking adapters are legacy/optional material. They are **not required by the default MarketMind workflow**, which is dataset-agnostic and accepts one generic CSV or XLSX dataset at a time.

Domain-specific column names, filenames, metrics, and business rules belong only in `src/domains/`. Generic modules in `src/core/`, `src/data/`, `src/analysis/`, `src/applications/`, `src/models/`, and `src/genai/` must not depend on them.

## 1. Default workflow versus optional adapters

| Concern | Default dataset-agnostic workflow | Optional legacy adapters |
|---|---|---|
| Input | One CSV or XLSX dataset; no required filenames or schema. | Olist files or banking-shaped records when explicitly used. |
| Detection | Structural schema, type, and semantic role inference. | Domain-specific schema recognition. |
| Quality/cleaning | Generic quality rules and approved cleaning policy. | Domain-specific interpretations layered on generic primitives. |
| Applications | Predefined generic catalogue with deterministic gates. | Historical Olist tasks or documented banking candidates only. |
| Requirement | Always available. | Not required; retained for regression/demonstration or contract documentation. |

The default pipeline must work without `src/domains/` knowledge. Milestone 15 is responsible for isolating legacy Olist behavior from the generic path.

## 2. Olist adapter — legacy example only

Olist is retained as an optional historical example and regression case.

### Allowed use

- Optional demonstration when the owner explicitly chooses to use Olist data.
- Regression testing after confirming that generic behavior is unaffected.
- Historical documentation of prior evaluation methodology and limitations.

### Not allowed in the default workflow

- Requiring Olist filenames or exact schemas.
- Requiring Olist-specific columns such as order, customer, review, or product fields.
- Reusing historical Olist metrics as MarketMind validation results.
- Applying Olist-specific 180-day windows, RFM definitions, rating-derived labels, or forecast defaults to arbitrary datasets.

### Legacy Olist shape

The historical implementation used separate e-commerce tables such as customers, orders, order items, payments, reviews, products, sellers, and category translation. Those names are documentation for the optional example only, not a target contract.

Historical results are preserved behind a historical-only banner in `docs/VALIDATION_RESULTS.md`. They belong to the superseded Olist-focused MVP and must not be presented as evidence of performance for the dataset-agnostic platform.

## 3. Banking adapter — legacy contract only

Banking remains optional and contract-only. No banking dataset is assumed available, and no banking model execution is approved.

### Target legacy contract

If a real, anonymized, owner-approved banking dataset is supplied in a separate decision, the adapter may document:

- Required fields: transaction id, entity id, timestamp, amount.
- Recommended fields: merchant/counterparty category, channel/device, region, currency, trustworthy fraud label.
- Candidate tasks: supervised fraud classification when labels exist, anomaly detection without labels, transaction category classification with confirmed labels.
- Feature families: amount scale/deviation, velocity, category/channel/location frequencies, time-of-day/day-of-week, entity history before cutoff.
- Evaluation: PR-AUC, precision, recall, and F1 for imbalanced classification; baselines required; time-aware splits where applicable.

### Execution boundary

- `execution_allowed=False` unless explicitly changed by owner decision.
- No synthetic or fake banking data for model execution.
- No names, account numbers, card numbers, credentials, or other sensitive identifiers in code, docs, or artifacts.
- Banking rules stay in `src/domains/` and never enter generic modules.

## 4. Ownership separation

| Concern | Generic core/data/applications | Optional domain adapter |
|---|---|---|
| Column detection | Structural profile and role inference | Domain-specific semantic interpretation |
| Validation | File/type/quality checks | Domain required-field checks |
| Cleaning | Safe/destructive generic policy | Domain meaning of transformations |
| Feature primitives | Generic preparation and evaluation helpers | Domain feature meanings and windows |
| Catalogue | Generic predefined contracts | Historical/domain candidate tasks |
| Privacy | Local-only storage and Git-ignore | Additional domain sensitivity rules |

## 5. Current status

Both adapters are legacy/optional. The approved target-state platform is the dataset-agnostic workflow described in `README.md`, `docs/ARCHITECTURE.md`, `docs/EXECUTION_FLOW.md`, and `docs/APPLICATION_CATALOGUE.md`.
