import pandas as pd

from src.core.profiling import profile_dataframe
from src.core.registry import AdapterRegistry
from src.core.recommender import TaskRecommender
from src.domains.ecommerce.adapter import EcommerceAdapter


def make_profile(columns):
    frame = pd.DataFrame({column: [1] for column in columns})
    return profile_dataframe(frame, name="ecommerce_fixture")


FULL_COLUMNS = (
    "customer_unique_id",
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "price",
    "review_comment_message",
    "review_score",
)


def test_detect_requires_two_ecommerce_signals():
    adapter = EcommerceAdapter()

    assert not adapter.detect(make_profile(["customer_unique_id"]))
    assert adapter.detect(make_profile(["customer_unique_id", "order_id"]))


def test_recommend_tasks_are_ready_with_full_schema():
    adapter = EcommerceAdapter()
    candidates = adapter.recommend_tasks(make_profile(FULL_COLUMNS))

    assert [candidate.name for candidate in candidates] == [
        "segmentation",
        "churn",
        "forecasting",
        "review_sentiment",
    ]
    assert all(candidate.missing_columns == () for candidate in candidates)


def test_recommend_tasks_reports_missing_columns():
    adapter = EcommerceAdapter()
    candidates = {candidate.name: candidate for candidate in adapter.recommend_tasks(make_profile(["customer_unique_id"]))}

    assert candidates["churn"].missing_columns == (
        "order_id",
        "order_purchase_timestamp",
        "order_status",
    )
    assert candidates["review_sentiment"].missing_columns == (
        "review_comment_message",
        "review_score",
    )


def test_build_feature_specs_uses_only_present_columns():
    adapter = EcommerceAdapter()
    specs = adapter.build_feature_specs(make_profile(FULL_COLUMNS))

    assert [spec.name for spec in specs] == [
        "recency_days",
        "frequency_orders",
        "monetary_value",
        "churn_label",
        "daily_revenue",
        "review_text_tfidf",
    ]


def test_evaluation_rules_match_approved_strategies():
    rules = EcommerceAdapter().evaluation_rules()

    assert rules["churn"].split_strategy == "time-based"
    assert "PR-AUC" in rules["churn"].metrics
    assert rules["forecasting"].split_strategy == "time-based"
    assert rules["segmentation"].split_strategy == "unsupervised"


def test_execution_boundary_mentions_deferred_geolocation():
    boundary = EcommerceAdapter().execution_boundary()

    assert "Geolocation is deferred" in boundary
    assert "approved pipeline" in boundary


def test_recommender_uses_registered_ecommerce_adapter():
    registry = AdapterRegistry()
    registry.register(EcommerceAdapter())
    recommender = TaskRecommender(registry)

    candidates = recommender.recommend(make_profile(FULL_COLUMNS))

    assert len(candidates) == 4
    assert candidates[0].name == "churn"
