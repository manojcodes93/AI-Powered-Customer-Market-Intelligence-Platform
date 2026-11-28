from collections.abc import Mapping

from src.core.profiling import DatasetProfile
from src.domains.base import EvaluationRule, FeatureSpec, TaskCandidate

EXPECTED_FILES = (
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
)

DEFERRED_FILES = ("olist_geolocation_dataset.csv",)

DETECTION_COLUMNS = frozenset(
    {
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
        "order_id",
        "order_item_id",
        "order_status",
        "order_purchase_timestamp",
        "product_id",
        "product_category_name",
        "seller_id",
        "payment_type",
        "review_id",
        "review_score",
        "review_comment_message",
    }
)

OBSERVATION_DAYS = 180
PREDICTION_DAYS = 180
EXCLUDED_ORDER_STATUSES = ("canceled", "unavailable")


class EcommerceAdapter:
    """Domain rules for Olist-style e-commerce data."""

    name = "ecommerce"

    def detect(self, profile: DatasetProfile) -> bool:
        """Return whether the profile contains enough e-commerce signals."""
        available = {column.name for column in profile.columns}
        return len(available & DETECTION_COLUMNS) >= 2

    def recommend_tasks(self, profile: DatasetProfile) -> list[TaskCandidate]:
        """Recommend approved e-commerce tasks from rule checks."""
        available = {column.name for column in profile.columns}
        return [
            self._segmentation_candidate(available),
            self._churn_candidate(available),
            self._forecasting_candidate(available),
            self._review_sentiment_candidate(available),
        ]

    def build_feature_specs(self, profile: DatasetProfile) -> list[FeatureSpec]:
        """Declare feature definitions for tasks whose source columns exist."""
        available = {column.name for column in profile.columns}
        specs: list[FeatureSpec] = []

        if {"customer_unique_id", "order_id", "order_purchase_timestamp", "price"} <= available:
            specs.extend(
                [
                    FeatureSpec("recency_days", ("order_purchase_timestamp",), "days_since_cutoff"),
                    FeatureSpec("frequency_orders", ("customer_unique_id", "order_id"), "distinct_count"),
                    FeatureSpec("monetary_value", ("price",), "sum"),
                ]
            )

        if {"customer_unique_id", "order_id", "order_purchase_timestamp", "order_status"} <= available:
            specs.append(
                FeatureSpec(
                    "churn_label",
                    ("customer_unique_id", "order_purchase_timestamp", "order_status"),
                    "inactivity_window",
                )
            )

        if {"order_id", "order_purchase_timestamp", "price"} <= available:
            specs.append(
                FeatureSpec("daily_revenue", ("order_purchase_timestamp", "price"), "time_aggregate")
            )

        if {"review_comment_message", "review_score"} <= available:
            specs.append(
                FeatureSpec("review_text_tfidf", ("review_comment_message",), "tfidf")
            )

        return specs

    def evaluation_rules(self) -> Mapping[str, EvaluationRule]:
        """Return evaluation rules for each recommended task."""
        return {
            "segmentation": EvaluationRule("unsupervised", ("silhouette", "cluster_size")),
            "churn": EvaluationRule("time-based", ("ROC-AUC", "PR-AUC", "precision", "recall")),
            "forecasting": EvaluationRule("time-based", ("MAE", "RMSE", "MAPE")),
            "review_sentiment": EvaluationRule("random", ("F1", "precision", "recall", "accuracy")),
        }

    def execution_boundary(self) -> str:
        """Describe the approved execution boundary for this domain."""
        return (
            "Olist is the active e-commerce dataset. Geolocation is deferred. "
            "Only user-approved pipelines may execute. No fake data may be generated."
        )

    @staticmethod
    def _missing(available: set[str], required: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(column for column in required if column not in available)

    def _segmentation_candidate(self, available: set[str]) -> TaskCandidate:
        required = ("customer_unique_id", "order_id", "order_purchase_timestamp", "price")
        return TaskCandidate(
            name="segmentation",
            domain=self.name,
            confidence=0.85,
            required_columns=required,
            missing_columns=self._missing(available, required),
            rationale="Customer identity, order timestamps, and monetary values support RFM segmentation.",
            split_strategy="unsupervised",
            metrics=("silhouette", "cluster_size"),
            parameters={"algorithm": "KMeans"},
        )

    def _churn_candidate(self, available: set[str]) -> TaskCandidate:
        required = ("customer_unique_id", "order_id", "order_purchase_timestamp", "order_status")
        return TaskCandidate(
            name="churn",
            domain=self.name,
            confidence=0.95,
            required_columns=required,
            missing_columns=self._missing(available, required),
            rationale="Customer order history supports 180-day inactivity churn labeling.",
            split_strategy="time-based",
            metrics=("ROC-AUC", "PR-AUC", "precision", "recall"),
            parameters={
                "observation_days": OBSERVATION_DAYS,
                "prediction_days": PREDICTION_DAYS,
                "excluded_order_statuses": EXCLUDED_ORDER_STATUSES,
            },
        )

    def _forecasting_candidate(self, available: set[str]) -> TaskCandidate:
        required = ("order_id", "order_purchase_timestamp", "price")
        return TaskCandidate(
            name="forecasting",
            domain=self.name,
            confidence=0.8,
            required_columns=required,
            missing_columns=self._missing(available, required),
            rationale="Dated orders and prices support time-aggregated sales forecasting.",
            split_strategy="time-based",
            metrics=("MAE", "RMSE", "MAPE"),
            parameters={"frequency": "day"},
        )

    def _review_sentiment_candidate(self, available: set[str]) -> TaskCandidate:
        required = ("review_comment_message", "review_score")
        return TaskCandidate(
            name="review_sentiment",
            domain=self.name,
            confidence=0.9,
            required_columns=required,
            missing_columns=self._missing(available, required),
            rationale="Review text and ratings support sentiment classification.",
            split_strategy="random",
            metrics=("F1", "precision", "recall", "accuracy"),
            parameters={"vectorizer": "TF-IDF", "transformers": False},
        )
