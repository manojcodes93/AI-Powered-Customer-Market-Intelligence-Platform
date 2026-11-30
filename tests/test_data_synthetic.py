import pandas as pd
import pytest

from src.data.ingestion import load_table
from src.data.synthetic import SyntheticScenario, generate_dataset, generate_dataset_suite


def test_generate_dataset_is_reproducible(tmp_path):
    first = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=60,
        seed=42,
        output_dir=tmp_path,
    )
    second = generate_dataset(
        SyntheticScenario.CUSTOMER_RETENTION,
        rows=60,
        seed=42,
        output_dir=tmp_path,
    )

    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert first.path == second.path
    assert first.rows == 60


@pytest.mark.parametrize("scenario", list(SyntheticScenario))
def test_every_scenario_generates_a_clean_csv(tmp_path, scenario):
    generated = generate_dataset(scenario, rows=60, output_dir=tmp_path)

    assert generated.path.exists()
    assert generated.frame.shape[0] == 60
    assert generated.metadata["injected_issues"] == {}
    loaded = load_table(generated.path)
    assert loaded.frame.shape[0] == 60


@pytest.mark.parametrize("scenario", list(SyntheticScenario))
def test_every_scenario_generates_a_problematic_xlsx(tmp_path, scenario):
    generated = generate_dataset(
        scenario,
        rows=60,
        variant="problematic",
        output_dir=tmp_path,
        file_format="xlsx",
    )

    assert generated.path.suffix == ".xlsx"
    assert generated.metadata["injected_issues"]
    loaded = load_table(generated.path)
    assert loaded.frame.shape == generated.frame.shape


def test_generated_problematic_datasets_include_expected_issues(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.PRODUCT_REVIEWS,
        rows=80,
        variant="problematic",
        output_dir=tmp_path,
    )
    issues = generated.metadata["injected_issues"]

    assert issues["missing_columns"]
    assert issues["mixed_numeric_values"]
    assert issues["invalid_dates"]
    assert issues["duplicate_rows_added"] >= 1
    assert issues["imbalanced_target"] == "rating"
    assert generated.frame["review_text"].isna().any()
    assert generated.frame["constant_flag"].nunique() == 1
    assert generated.frame["free_text_code"].nunique() > 10


def test_generate_dataset_suite_covers_scenarios_variants_and_formats(tmp_path):
    generated = generate_dataset_suite(tmp_path, rows=40)

    assert len(generated) == len(SyntheticScenario) * 2 * 2
    assert {item.scenario for item in generated} == set(SyntheticScenario)
    assert {item.variant for item in generated} == {"clean", "problematic"}
    assert {item.file_format for item in generated} == {"csv", "xlsx"}
    assert all(item.path.exists() for item in generated)


def test_generate_dataset_can_create_duplicate_headers(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=40,
        output_dir=tmp_path,
        include_duplicate_headers=True,
    )

    with pytest.raises(ValueError, match="Duplicate column names"):
        load_table(generated.path)


def test_generate_dataset_can_create_multiple_xlsx_sheets(tmp_path):
    generated = generate_dataset(
        SyntheticScenario.GENERAL_TABULAR,
        rows=40,
        output_dir=tmp_path,
        file_format="xlsx",
        include_multiple_sheets=True,
    )

    with pytest.raises(ValueError, match="exactly one sheet"):
        load_table(generated.path)


def test_generate_dataset_rejects_unknown_options(tmp_path):
    with pytest.raises(ValueError, match="variant"):
        generate_dataset(
            SyntheticScenario.GENERAL_TABULAR,
            rows=10,
            variant="broken",
            output_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="file_format"):
        generate_dataset(
            SyntheticScenario.GENERAL_TABULAR,
            rows=10,
            file_format="parquet",
            output_dir=tmp_path,
        )
