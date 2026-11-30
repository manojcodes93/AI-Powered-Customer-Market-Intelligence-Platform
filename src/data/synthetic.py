from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import INTEGRATION_DATA_DIR


class SyntheticScenario(str, Enum):
    """Supported locally generated integration-validation scenarios."""

    ECOMMERCE_TRANSACTIONS = "ecommerce_transactions"
    CUSTOMER_RETENTION = "customer_retention"
    EMPLOYEE_ATTRITION = "employee_attrition"
    SALES_TIME_SERIES = "sales_time_series"
    PRODUCT_REVIEWS = "product_reviews"
    GENERAL_TABULAR = "general_tabular"


@dataclass
class SyntheticDataset:
    """One generated local dataset with source and validation metadata."""

    scenario: SyntheticScenario
    variant: str
    path: Path
    frame: pd.DataFrame
    rows: int
    seed: int
    file_format: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe description of the generated dataset."""
        return {
            "scenario": self.scenario.value,
            "variant": self.variant,
            "path": str(self.path),
            "rows": self.rows,
            "seed": self.seed,
            "file_format": self.file_format,
            "columns": [str(column) for column in self.frame.columns],
            "metadata": self.metadata,
        }


def _dates(rng: np.random.Generator, rows: int, start: str = "2024-01-01") -> pd.Series:
    offset = rng.integers(0, 365, size=rows)
    return pd.to_datetime(start) + pd.to_timedelta(offset, unit="D")


def _ecommerce_transactions(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    categories = np.array(["electronics", "home", "fashion", "books", "sports"])
    payment_methods = np.array(["card", "bank_transfer", "cash", "wallet"])
    statuses = np.array(["completed", "completed", "completed", "returned", "cancelled"])
    quantity = rng.integers(1, 6, size=rows)
    unit_price = np.round(rng.uniform(8, 250, size=rows), 2)
    frame = pd.DataFrame(
        {
            "order_id": [f"ORD-{index:06d}" for index in range(1, rows + 1)],
            "customer_id": [f"CUST-{value:04d}" for value in rng.integers(1, max(2, rows // 4), size=rows)],
            "order_date": _dates(rng, rows),
            "product_category": rng.choice(categories, size=rows),
            "quantity": quantity,
            "unit_price": unit_price,
            "payment_method": rng.choice(payment_methods, size=rows),
            "shipping_days": rng.integers(1, 15, size=rows),
            "order_status": rng.choice(statuses, size=rows),
        }
    )
    frame["total_amount"] = np.round(frame["quantity"] * frame["unit_price"], 2)
    return frame


def _customer_retention(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    tenure = rng.integers(1, 73, size=rows)
    monthly_charges = np.round(rng.uniform(20, 140, size=rows), 2)
    support_tickets = rng.poisson(1.2, size=rows)
    risk = tenure / 72 * -1.1 + support_tickets * 0.35 + monthly_charges / 140 * 0.5
    probability = 1 / (1 + np.exp(-risk))
    frame = pd.DataFrame(
        {
            "customer_id": [f"C-{index:06d}" for index in range(1, rows + 1)],
            "signup_date": _dates(rng, rows, start="2022-01-01"),
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "contract_type": rng.choice(["monthly", "annual", "two_year"], size=rows, p=[0.55, 0.3, 0.15]),
            "service_tier": rng.choice(["basic", "standard", "premium"], size=rows),
        }
    )
    frame["churn_label"] = np.where(rng.random(size=rows) < probability, "yes", "no")
    return frame


def _employee_attrition(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    satisfaction = np.round(rng.uniform(1, 5, size=rows), 2)
    overtime = rng.integers(0, 25, size=rows)
    tenure = rng.integers(0, 16, size=rows)
    risk = (5 - satisfaction) * 0.45 + overtime * 0.04 - tenure * 0.08
    probability = 1 / (1 + np.exp(-risk))
    return pd.DataFrame(
        {
            "employee_id": [f"EMP-{index:05d}" for index in range(1, rows + 1)],
            "department": rng.choice(["sales", "engineering", "finance", "operations"], size=rows),
            "job_level": rng.integers(1, 6, size=rows),
            "tenure_years": tenure,
            "monthly_salary": np.round(rng.uniform(3000, 14000, size=rows), 2),
            "overtime_hours": overtime,
            "satisfaction_score": satisfaction,
            "attrition_label": np.where(rng.random(size=rows) < probability, "yes", "no"),
        }
    )


def _sales_time_series(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(np.arange(rows), unit="D")
    trend = np.linspace(100, 180, rows)
    seasonality = 20 * np.sin(np.arange(rows) * 2 * np.pi / 30)
    noise = rng.normal(0, 8, size=rows)
    units = np.maximum(1, np.round(trend + seasonality + noise)).astype(int)
    unit_price = np.round(rng.uniform(15, 90, size=rows), 2)
    discount = np.round(rng.uniform(0, 0.25, size=rows), 3)
    frame = pd.DataFrame(
        {
            "sale_date": dates,
            "product_line": rng.choice(["alpha", "beta", "gamma"], size=rows),
            "region": rng.choice(["north", "south", "east", "west"], size=rows),
            "units_sold": units,
            "unit_price": unit_price,
            "discount_pct": discount,
        }
    )
    frame["revenue"] = np.round(units * unit_price * (1 - discount), 2)
    return frame


def _reviews(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    positive = [
        "Great product and fast delivery",
        "Excellent quality, very happy with this purchase",
        "The team loved it and would buy again",
    ]
    neutral = ["Arrived on time and works as expected", "Good value for the price overall"]
    negative = ["Product stopped working after a week", "Poor packaging and slow support response"]
    rating = rng.choice([1, 2, 3, 4, 5], size=rows, p=[0.08, 0.12, 0.2, 0.35, 0.25])
    texts: list[str] = []
    for value in rating:
        if value >= 4:
            texts.append(str(rng.choice(positive)))
        elif value == 3:
            texts.append(str(rng.choice(neutral)))
        else:
            texts.append(str(rng.choice(negative)))
    return pd.DataFrame(
        {
            "review_id": [f"REV-{index:06d}" for index in range(1, rows + 1)],
            "product_id": [f"P-{value:03d}" for value in rng.integers(1, 30, size=rows)],
            "review_date": _dates(rng, rows),
            "reviewer_name": [f"Reviewer {value}" for value in rng.integers(1, 100, size=rows)],
            "review_text": texts,
            "rating": rating,
            "helpful_votes": rng.integers(0, 40, size=rows),
        }
    )


def _general_tabular(rng: np.random.Generator, rows: int) -> pd.DataFrame:
    value_a = rng.normal(50, 12, size=rows)
    value_b = value_a * 0.6 + rng.normal(0, 5, size=rows)
    return pd.DataFrame(
        {
            "record_id": [f"R-{index:06d}" for index in range(1, rows + 1)],
            "value_a": np.round(value_a, 3),
            "value_b": np.round(value_b, 3),
            "category_code": rng.choice(["alpha", "beta", "gamma", "delta"], size=rows),
            "is_active": rng.choice([True, False], size=rows, p=[0.7, 0.3]),
            "notes": [f"note {value}" for value in rng.integers(1, 50, size=rows)],
        }
    )


def _generate_clean(scenario: SyntheticScenario, rng: np.random.Generator, rows: int) -> pd.DataFrame:
    builders = {
        SyntheticScenario.ECOMMERCE_TRANSACTIONS: _ecommerce_transactions,
        SyntheticScenario.CUSTOMER_RETENTION: _customer_retention,
        SyntheticScenario.EMPLOYEE_ATTRITION: _employee_attrition,
        SyntheticScenario.SALES_TIME_SERIES: _sales_time_series,
        SyntheticScenario.PRODUCT_REVIEWS: _reviews,
        SyntheticScenario.GENERAL_TABULAR: _general_tabular,
    }
    return builders[scenario](rng, rows)


def _apply_problematic(
    frame: pd.DataFrame,
    *,
    rng: np.random.Generator,
    scenario: SyntheticScenario,
) -> pd.DataFrame:
    problematic = frame.copy()
    if len(problematic) == 0:
        return problematic

    target_columns = {
        SyntheticScenario.ECOMMERCE_TRANSACTIONS: "order_status",
        SyntheticScenario.CUSTOMER_RETENTION: "churn_label",
        SyntheticScenario.EMPLOYEE_ATTRITION: "attrition_label",
        SyntheticScenario.PRODUCT_REVIEWS: "rating",
    }

    object_columns = list(problematic.select_dtypes(include=["object", "string"]).columns)
    if object_columns:
        column = object_columns[0]
        indices = rng.choice(len(problematic), size=max(1, len(problematic) // 20), replace=False)
        problematic.loc[indices, column] = problematic.loc[indices, column].map(
            lambda value: f"  {value}  " if pd.notna(value) else value
        )

    missing_candidates = [
        column
        for column in problematic.columns
        if column not in {"order_id", "customer_id", "employee_id", "review_id", "record_id"}
    ][:2]
    for column in missing_candidates:
        indices = rng.choice(len(problematic), size=max(1, len(problematic) // 20), replace=False)
        problematic.loc[indices, column] = np.nan

    blank_candidates = [column for column in object_columns if column not in missing_candidates]
    if blank_candidates:
        index = int(rng.integers(0, len(problematic)))
        problematic.loc[index, blank_candidates[0]] = "   "

    numeric_columns = list(problematic.select_dtypes(include=[np.number]).columns)
    numeric_candidates = [column for column in numeric_columns if column not in missing_candidates]
    mixed_values: dict[str, Any] = {}
    if numeric_candidates:
        column = numeric_candidates[0]
        problematic[column] = problematic[column].astype(object)
        index = int(rng.integers(0, len(problematic)))
        problematic.loc[index, column] = "not_a_number"
        mixed_values[column] = "not_a_number"

    date_columns = [
        column for column in problematic.columns if "date" in str(column).lower() or "time" in str(column).lower()
    ]
    invalid_dates: dict[str, Any] = {}
    if date_columns:
        problematic[date_columns[0]] = problematic[date_columns[0]].astype(object)
        index = int(rng.integers(0, len(problematic)))
        problematic.loc[index, date_columns[0]] = "invalid-date"
        invalid_dates[date_columns[0]] = "invalid-date"

    duplicate_count = min(10, max(1, len(problematic) // 100))
    duplicates = problematic.sample(n=duplicate_count, random_state=int(rng.integers(0, 100000)))
    problematic = pd.concat([problematic, duplicates], ignore_index=True)

    problematic["free_text_code"] = [f"code-{value}" for value in rng.integers(0, len(problematic) * 2, size=len(problematic))]
    problematic["constant_flag"] = "same"

    target = target_columns.get(scenario)
    if target and target in problematic.columns:
        values = problematic[target].dropna().unique()
        if len(values) >= 2:
            majority = sorted(values, key=str)[0]
            split = int(len(problematic) * 0.9)
            problematic.loc[:split, target] = majority

    if "review_text" in problematic.columns:
        duplicate_index = int(rng.integers(0, len(problematic) - 1))
        problematic.loc[duplicate_index + 1, "review_text"] = problematic.loc[duplicate_index, "review_text"]
        missing_index = int(rng.integers(0, len(problematic)))
        problematic.loc[missing_index, "review_text"] = np.nan

    problematic.attrs["injected_issues"] = {
        "missing_columns": missing_candidates,
        "mixed_numeric_values": mixed_values,
        "invalid_dates": invalid_dates,
        "duplicate_rows_added": duplicate_count,
        "high_cardinality_column": "free_text_code",
        "constant_column": "constant_flag",
        "imbalanced_target": target,
    }
    return problematic


def _resolve_rows(rows: int | dict[str, int], scenario: SyntheticScenario) -> int:
    if isinstance(rows, dict):
        return int(rows.get(scenario.value, 300))
    return int(rows)


def _write_dataset(
    frame: pd.DataFrame,
    path: Path,
    *,
    file_format: str,
    include_multiple_sheets: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if file_format == "csv":
        frame.to_csv(path, index=False)
        return
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="dataset", index=False)
        if include_multiple_sheets:
            pd.DataFrame({"ignored_column": [1, 2, 3]}).to_excel(
                writer, sheet_name="second_sheet", index=False
            )


def generate_dataset(
    scenario: SyntheticScenario | str,
    *,
    rows: int = 300,
    seed: int = 20261130,
    variant: str = "clean",
    output_dir: str | Path | None = None,
    file_format: str = "csv",
    include_duplicate_headers: bool = False,
    include_multiple_sheets: bool = False,
) -> SyntheticDataset:
    """Generate one reproducible local dataset for integration validation."""
    selected = SyntheticScenario(scenario)
    if variant not in {"clean", "problematic"}:
        raise ValueError("variant must be 'clean' or 'problematic'")
    if file_format not in {"csv", "xlsx"}:
        raise ValueError("file_format must be 'csv' or 'xlsx'")
    if rows < 0:
        raise ValueError("rows must be non-negative")

    rng = np.random.default_rng(seed)
    frame = _generate_clean(selected, rng, rows)
    if variant == "problematic":
        frame = _apply_problematic(frame, rng=rng, scenario=selected)

    if include_duplicate_headers and len(frame.columns) > 1:
        columns = list(frame.columns)
        columns[1] = columns[0]
        frame.columns = columns

    root = Path(output_dir) if output_dir is not None else INTEGRATION_DATA_DIR
    suffix = "csv" if file_format == "csv" else "xlsx"
    path = root / f"{selected.value}_{variant}.{suffix}"
    _write_dataset(
        frame,
        path,
        file_format=file_format,
        include_multiple_sheets=include_multiple_sheets,
    )
    return SyntheticDataset(
        scenario=selected,
        variant=variant,
        path=path,
        frame=frame,
        rows=len(frame),
        seed=seed,
        file_format=file_format,
        metadata={
            "variant": variant,
            "include_duplicate_headers": include_duplicate_headers,
            "include_multiple_sheets": include_multiple_sheets,
            "injected_issues": frame.attrs.get("injected_issues", {}),
        },
    )


def generate_dataset_suite(
    output_dir: str | Path | None = None,
    *,
    rows: int | dict[str, int] = 300,
    seed: int = 20261130,
    formats: tuple[str, ...] = ("csv", "xlsx"),
) -> list[SyntheticDataset]:
    """Generate clean and problematic variants for every supported scenario."""
    generated: list[SyntheticDataset] = []
    for scenario_index, scenario in enumerate(SyntheticScenario):
        scenario_rows = _resolve_rows(rows, scenario)
        for variant in ("clean", "problematic"):
            for format_index, file_format in enumerate(formats):
                generated.append(
                    generate_dataset(
                        scenario,
                        rows=scenario_rows,
                        seed=seed + scenario_index * 100 + format_index,
                        variant=variant,
                        output_dir=output_dir,
                        file_format=file_format,
                    )
                )
    return generated
