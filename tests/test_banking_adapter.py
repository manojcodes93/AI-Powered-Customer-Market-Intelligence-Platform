import pandas as pd

from src.core.profiling import profile_dataframe
from src.domains.banking.adapter import BankingAdapter


def profile_for(frame):
    return profile_dataframe(frame, name="banking_sample", date_threshold=0.5)


def test_banking_adapter_detects_canonical_schema():
    frame = pd.DataFrame(
        {
            "transaction_id": ["t1", "t2"],
            "entity_id": ["e1", "e2"],
            "timestamp": ["2024-01-01", "2024-01-02"],
            "amount": [10.0, 20.0],
        }
    )

    assert BankingAdapter().detect(profile_for(frame)) is True


def test_banking_adapter_detects_supported_aliases():
    frame = pd.DataFrame(
        {
            "transaction_id": ["t1", "t2"],
            "account_id": ["a1", "a2"],
            "transaction_date": ["2024-01-01", "2024-01-02"],
            "transaction_amount": [10.0, 20.0],
        }
    )

    assert BankingAdapter().detect(profile_for(frame)) is True


def test_banking_adapter_rejects_incomplete_schema():
    frame = pd.DataFrame({"transaction_id": ["t1"], "amount": [10.0]})

    assert BankingAdapter().detect(profile_for(frame)) is False


def test_banking_adapter_recommendations_are_not_executable():
    frame = pd.DataFrame(
        {
            "transaction_id": ["t1", "t2"],
            "entity_id": ["e1", "e2"],
            "timestamp": ["2024-01-01", "2024-01-02"],
            "amount": [10.0, 20.0],
            "fraud_label": [0, 1],
        }
    )
    adapter = BankingAdapter()

    tasks = adapter.recommend_tasks(profile_for(frame))

    assert [task.name for task in tasks] == [
        "fraud_classification",
        "transaction_anomaly_detection",
        "transaction_category_classification",
    ]
    assert all(task.parameters["execution_allowed"] is False for task in tasks)


def test_banking_adapter_documents_features_and_boundary():
    adapter = BankingAdapter()
    profile = profile_for(
        pd.DataFrame(
            {
                "transaction_id": ["t1"],
                "entity_id": ["e1"],
                "timestamp": ["2024-01-01"],
                "amount": [10.0],
            }
        )
    )

    features = adapter.build_feature_specs(profile)
    rules = adapter.evaluation_rules()

    assert {feature.name for feature in features} >= {
        "amount_scale",
        "velocity_counts",
        "hour_of_day",
    }
    assert "PR-AUC" in rules["fraud_classification"].metrics
    assert "No banking model may execute" in adapter.execution_boundary()
