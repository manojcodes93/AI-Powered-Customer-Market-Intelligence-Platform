import pandas as pd
import pytest

from src.applications.catalogue import get_application
from src.applications.compatibility import score_compatibility
from src.core.orchestration import DatasetManager
from src.data.quality import assess_quality
from src.data.schema import infer_schema
from src.data.synthetic import SyntheticScenario, generate_dataset


def test_empty_generated_dataset_is_rejected(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=0,
        output_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="no rows|at least 1 rows"):
        DatasetManager().ingest(generated.path)


def test_very_small_dataset_reports_unsupported_ml_applications(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.EMPLOYEE_ATTRITION,
        rows=4,
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)

    result = score_compatibility(
        session.frame,
        get_application("classification"),
        schema=session.schema,
    )

    assert result.status == "unsupported"
    assert any("rows" in item for item in result.missing)


def test_large_generated_dataset_profiles_successfully(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.SALES_TIME_SERIES,
        rows=5000,
        output_dir=tmp_path,
    )

    manager = DatasetManager()
    session = manager.ingest(generated.path)
    session = manager.clean()
    eda = manager.analyze()

    assert session.record.row_count == 5000
    assert eda.findings


def test_problematic_dataset_mixed_and_invalid_values_are_reported(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.ECOMMERCE_TRANSACTIONS,
        rows=60,
        variant="problematic",
        output_dir=tmp_path,
    )

    manager = DatasetManager()
    session = manager.ingest(generated.path)
    session = manager.clean()
    changes = session.cleaning_result.changes

    assert "not_a_number" in generated.frame.astype(str).values
    assert "invalid-date" in generated.frame.astype(str).values
    assert changes["coerced_numeric_columns"]
    assert changes["parsed_date_columns"]
    assert session.quality_after is not None
    assert session.quality_after.missing_cells >= session.quality_before.missing_cells


def test_high_cardinality_and_constant_columns_are_profiled(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=60,
        variant="problematic",
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)

    schema = infer_schema(session.frame)
    quality = assess_quality(session.frame, schema)

    assert session.frame["free_text_code"].nunique() > 10
    assert session.frame["constant_flag"].nunique() == 1
    profiled = {column.name: column for column in quality.columns}
    assert profiled["constant_flag"].unique_count == 1
    assert profiled["free_text_code"].unique_count > 10


def test_reviews_include_missing_and_duplicate_text(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.PRODUCT_REVIEWS,
        rows=80,
        variant="problematic",
        output_dir=tmp_path,
    )

    texts = generated.frame["review_text"]

    assert texts.isna().any()
    assert texts.duplicated().any()


def test_imbalanced_target_is_generated(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=200,
        variant="problematic",
        output_dir=tmp_path,
    )
    counts = generated.frame["churn_label"].value_counts(normalize=True)

    assert counts.max() >= 0.85


def test_missing_and_ambiguous_targets_are_handled():
    frame = pd.DataFrame(
        {
            "category_a": ["a", "b"] * 20,
            "category_b": ["x", "y"] * 20,
            "value": list(range(40)),
        }
    )

    inference = infer_schema(frame).roles
    assert len(inference.target_candidates) >= 2

    result = score_compatibility(frame, get_application("classification"))
    assert any("unambiguous target column" in item for item in result.needs_confirmation)

    no_target = pd.DataFrame({"value_a": [1, 2, 3, 4], "value_b": [4, 3, 2, 1]})
    unsupported = score_compatibility(no_target, get_application("classification"))
    assert "a target column" in unsupported.missing


def test_categorical_target_is_unsupported_for_regression(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=80,
        output_dir=tmp_path,
    )
    manager = DatasetManager()
    session = manager.ingest(generated.path)
    roles = manager.confirm_roles(
        target="churn_label",
        features=["tenure_months", "monthly_charges"],
    )

    result = score_compatibility(
        session.frame,
        get_application("regression"),
        schema=session.schema,
        roles=roles,
    )

    assert result.status == "unsupported"
    assert any("numeric target" in item for item in result.missing)
