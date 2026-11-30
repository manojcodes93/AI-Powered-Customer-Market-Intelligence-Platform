from io import BytesIO

import pandas as pd

from src.core.orchestration import DatasetManager


def test_manager_ingests_cleans_and_confirms_roles():
    source = BytesIO(
        b" customer_id ,order_date,amount,churn_label\n"
        b"1,2024-01-01,10,no\n"
        b"2,2024-01-02,20,yes\n"
        b"3,2024-01-03,30,no\n"
    )
    source.name = "customers.csv"
    manager = DatasetManager()

    session = manager.ingest(source)
    assert session.record.name == "customers.csv"
    assert session.validation.is_valid
    assert session.quality_before.row_count == 3

    manager.clean()
    assert "customer_id" in session.record.frame.columns

    roles = manager.confirm_roles(target="churn_label", features=["amount"])
    assert roles.target == "churn_label"
    assert roles.features == ("amount",)


def test_manager_context_contains_no_raw_dataset_rows():
    source = BytesIO(b"id,secret_value\n1,UNIQUE_ROW_TOKEN_XYZ\n2,other\n")
    source.name = "private.csv"
    manager = DatasetManager()

    manager.ingest(source)
    context_text = pd.json_normalize(manager.context()).to_json()

    assert "UNIQUE_ROW_TOKEN_XYZ" not in context_text


def test_manager_persists_dataset_to_sqlite(tmp_path, monkeypatch):
    import src.core.orchestration as orchestration

    monkeypatch.setattr(orchestration, "DATABASE_PATH", tmp_path / "marketmind.db")
    source = BytesIO(b"id,value\n1,10\n2,20\n")
    source.name = "persist.csv"
    manager = DatasetManager()
    manager.ingest(source)

    table_name = manager.persist_dataset()
    loaded = manager.load_persisted(table_name)

    assert table_name == "persist_csv_01"
    assert loaded.shape == (2, 2)


def test_manager_requires_ingestion_before_cleaning():
    manager = DatasetManager()

    try:
        manager.clean()
    except RuntimeError as error:
        assert "No dataset" in str(error)
    else:
        raise AssertionError("clean() should require an ingested dataset")
