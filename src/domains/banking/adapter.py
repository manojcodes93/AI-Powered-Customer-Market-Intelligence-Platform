from collections.abc import Mapping

from src.core.profiling import DatasetProfile
from src.domains.base import EvaluationRule, FeatureSpec, TaskCandidate

TRANSACTION_ID_COLUMNS = ("transaction_id",)
ENTITY_ID_COLUMNS = ("entity_id", "account_id", "customer_id")
TIMESTAMP_COLUMNS = ("timestamp", "transaction_timestamp", "transaction_date")
AMOUNT_COLUMNS = ("amount", "transaction_amount")
FRAUD_LABEL_COLUMNS = ("fraud_label", "is_fraud")
CATEGORY_LABEL_COLUMNS = ("category", "transaction_category")


class BankingAdapter:
    """Documentation-first contract for approved banking data."""

    name = "banking"

    def detect(self, profile: DatasetProfile) -> bool:
        """Return whether the profile has the minimum banking schema."""
        available = {column.name for column in profile.columns}
        return all(
            self._first_present(available, candidates) is not None
            for candidates in (
                TRANSACTION_ID_COLUMNS,
                ENTITY_ID_COLUMNS,
                TIMESTAMP_COLUMNS,
                AMOUNT_COLUMNS,
            )
        )

    def recommend_tasks(self, profile: DatasetProfile) -> list[TaskCandidate]:
        """Return rule-based banking task candidates without executing them."""
        available = {column.name for column in profile.columns}
        transaction_id = self._first_present(available, TRANSACTION_ID_COLUMNS) or "transaction_id"
        entity_id = self._first_present(available, ENTITY_ID_COLUMNS) or "entity_id"
        timestamp = self._first_present(available, TIMESTAMP_COLUMNS) or "timestamp"
        amount = self._first_present(available, AMOUNT_COLUMNS) or "amount"
        fraud_label = self._first_present(available, FRAUD_LABEL_COLUMNS) or "fraud_label"
        category_label = self._first_present(available, CATEGORY_LABEL_COLUMNS) or "category"
        core = (transaction_id, entity_id, timestamp, amount)

        return [
            TaskCandidate(
                name="fraud_classification",
                domain=self.name,
                confidence=0.9 if fraud_label in available else 0.3,
                required_columns=core + (fraud_label,),
                missing_columns=self._missing(available, core + (fraud_label,)),
                rationale="Supervised fraud detection requires a trustworthy label and transaction history.",
                split_strategy="time-based",
                metrics=("PR-AUC", "precision", "recall", "F1"),
                parameters={"execution_allowed": False},
            ),
            TaskCandidate(
                name="transaction_anomaly_detection",
                domain=self.name,
                confidence=0.7,
                required_columns=core,
                missing_columns=self._missing(available, core),
                rationale="Transaction history supports unsupervised anomaly scoring without labels.",
                split_strategy="time-based",
                metrics=("precision", "recall", "F1"),
                parameters={"execution_allowed": False},
            ),
            TaskCandidate(
                name="transaction_category_classification",
                domain=self.name,
                confidence=0.6 if category_label in available else 0.2,
                required_columns=core + (category_label,),
                missing_columns=self._missing(available, core + (category_label,)),
                rationale="Categorized historical transactions support category prediction.",
                split_strategy="time-based",
                metrics=("F1", "precision", "recall"),
                parameters={"execution_allowed": False},
            ),
        ]

    def build_feature_specs(self, profile: DatasetProfile) -> list[FeatureSpec]:
        """Declare banking feature definitions without computing them."""
        available = {column.name for column in profile.columns}
        entity_id = self._first_present(available, ENTITY_ID_COLUMNS) or "entity_id"
        timestamp = self._first_present(available, TIMESTAMP_COLUMNS) or "timestamp"
        amount = self._first_present(available, AMOUNT_COLUMNS) or "amount"
        category = self._first_present(available, CATEGORY_LABEL_COLUMNS) or "category"

        return [
            FeatureSpec("amount_scale", (amount,), "numeric_scale"),
            FeatureSpec("amount_deviation", (amount, entity_id), "entity_relative_deviation"),
            FeatureSpec("velocity_counts", (entity_id, timestamp), "fixed_window_count"),
            FeatureSpec("hour_of_day", (timestamp,), "calendar_extraction"),
            FeatureSpec("day_of_week", (timestamp,), "calendar_extraction"),
            FeatureSpec("category_frequency", (category,), "frequency_encoding"),
        ]

    def evaluation_rules(self) -> Mapping[str, EvaluationRule]:
        """Return imbalance-aware banking evaluation rules."""
        return {
            "fraud_classification": EvaluationRule(
                "time-based",
                ("PR-AUC", "precision", "recall", "F1"),
            ),
            "transaction_anomaly_detection": EvaluationRule(
                "time-based",
                ("precision", "recall", "F1"),
            ),
            "transaction_category_classification": EvaluationRule(
                "time-based",
                ("F1", "precision", "recall"),
            ),
        }

    def execution_boundary(self) -> str:
        """State the approved banking execution boundary."""
        return (
            "Banking adapter documentation and feature contracts are approved. "
            "No banking model may execute until a real anonymized dataset is supplied and approved. "
            "No fake or synthetic banking data may be generated. "
            "Sensitive identifiers must never be committed."
        )

    @staticmethod
    def _first_present(available: set[str], candidates: tuple[str, ...]) -> str | None:
        return next((column for column in candidates if column in available), None)

    @staticmethod
    def _missing(available: set[str], required: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(column for column in required if column not in available)
