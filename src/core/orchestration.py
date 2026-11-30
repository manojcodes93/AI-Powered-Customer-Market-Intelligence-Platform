from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.analysis.dataset_eda import EDAResult, run_eda
from src.config import DATABASE_PATH
from src.data.cleaning import (
    CleaningAction,
    CleaningResult,
    apply_cleaning_plan,
    build_cleaning_plan,
)
from src.data.dataset_registry import DatasetRecord, DatasetRegistry
from src.data.ingestion import load_table
from src.data.quality import QualityReport, assess_quality
from src.data.roles import ConfirmedRoles, RoleInference, confirm_roles
from src.data.schema import SchemaResult, infer_schema
from src.data.storage import load_dataframe, save_dataframe
from src.data.validator import ValidationResult, validate_dataframe


@dataclass
class DatasetSession:
    """Current dataset state across profiling, cleaning, and analysis."""

    record: DatasetRecord
    validation: ValidationResult
    schema: SchemaResult
    role_inference: RoleInference
    quality_before: QualityReport
    cleaning_plan: list[CleaningAction]
    cleaning_result: CleaningResult | None = None
    quality_after: QualityReport | None = None
    confirmed_roles: ConfirmedRoles | None = None
    eda: EDAResult | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)

    @property
    def frame(self) -> pd.DataFrame:
        return self.record.frame

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.record.dataset_id,
            "name": self.record.name,
            "rows": self.record.row_count,
            "columns": self.record.column_count,
            "validation": {
                "is_valid": self.validation.is_valid,
                "errors": self.validation.errors,
                "warnings": self.validation.warnings,
            },
            "schema": [column.__dict__ for column in self.schema.columns],
            "roles": [suggestion.__dict__ for suggestion in self.role_inference.suggestions],
            "target_candidates": self.role_inference.target_candidates,
            "feature_candidates": self.role_inference.feature_candidates,
            "quality_before": self.quality_before.to_dict(),
            "quality_after": self.quality_after.to_dict() if self.quality_after else None,
            "cleaning_plan": [action.to_dict() for action in self.cleaning_plan],
            "cleaning_applied": (
                [action.to_dict() for action in self.cleaning_result.applied]
                if self.cleaning_result
                else []
            ),
            "cleaning_skipped": (
                [action.to_dict() for action in self.cleaning_result.skipped]
                if self.cleaning_result
                else []
            ),
            "confirmed_roles": (
                {
                    "target": self.confirmed_roles.target,
                    "features": list(self.confirmed_roles.features),
                    "datetime_column": self.confirmed_roles.datetime_column,
                    "text_columns": list(self.confirmed_roles.text_columns),
                    "assignments": self.confirmed_roles.assignments,
                }
                if self.confirmed_roles
                else None
            ),
            "eda": self.eda.to_dict() if self.eda else None,
        }


class DatasetManager:
    """Coordinate one active dataset through approved data preparation."""

    def __init__(self) -> None:
        self.registry = DatasetRegistry()
        self.session: DatasetSession | None = None

    def reset(self) -> None:
        """Clear all session state before switching datasets."""
        self.registry.clear()
        self.session = None

    def ingest(self, source: Any, *, name: str | None = None) -> DatasetSession:
        """Load, validate, and profile one CSV or XLSX dataset."""
        self.reset()
        loaded = load_table(source, name=name)
        validation = validate_dataframe(loaded.frame, name=loaded.name)
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))

        record = self.registry.add(
            loaded.frame,
            name=loaded.name,
            original_name=loaded.name,
            source_type=loaded.source_type,
            metadata={"suffix": loaded.suffix, **loaded.metadata},
        )
        schema = infer_schema(record.frame)
        quality = assess_quality(record.frame, schema)
        plan = build_cleaning_plan(record.frame, schema, quality)
        self.session = DatasetSession(
            record=record,
            validation=validation,
            schema=schema,
            role_inference=schema.roles,
            quality_before=quality,
            cleaning_plan=plan,
        )
        return self.session

    def clean(self, *, approved_actions: set[str] | None = None) -> DatasetSession:
        """Apply safe cleaning and any explicitly approved destructive actions."""
        session = self._require_session()
        result = apply_cleaning_plan(
            session.record.frame,
            session.cleaning_plan,
            approved_actions=approved_actions,
        )
        self.registry.update_frame(session.record.dataset_id, result.frame)
        schema = infer_schema(result.frame)
        quality = assess_quality(result.frame, schema)
        session.cleaning_result = result
        session.quality_after = quality
        session.schema = schema
        session.role_inference = schema.roles
        session.cleaning_plan = build_cleaning_plan(result.frame, schema, quality)
        session.confirmed_roles = None
        session.eda = None
        session.artifacts.pop("eda", None)
        return session

    def analyze(self) -> EDAResult:
        """Run automatic EDA and deterministic findings on the current frame."""
        session = self._require_session()
        quality = session.quality_after or session.quality_before
        eda = run_eda(session.frame, schema=session.schema, quality=quality)
        session.eda = eda
        session.artifacts["eda"] = eda.to_dict()
        return eda

    def confirm_roles(
        self,
        *,
        target: str | None = None,
        features: list[str] | None = None,
        datetime_column: str | None = None,
        text_columns: list[str] | None = None,
        role_overrides: dict[str, Any] | None = None,
    ) -> ConfirmedRoles:
        """Store explicit owner decisions for roles, target, and features."""
        session = self._require_session()
        roles = confirm_roles(
            session.role_inference,
            target=target,
            features=features,
            datetime_column=datetime_column,
            text_columns=text_columns,
            role_overrides=role_overrides,
        )
        session.confirmed_roles = roles
        return roles

    def context(self) -> dict[str, Any]:
        """Return a Groq-safe context containing no raw dataset rows."""
        session = self._require_session()
        return {
            "dataset": {
                "name": session.record.name,
                "rows": session.record.row_count,
                "columns": session.record.column_count,
            },
            "schema": [column.__dict__ for column in session.schema.columns],
            "roles": [suggestion.__dict__ for suggestion in session.role_inference.suggestions],
            "quality": (
                session.quality_after.to_dict() if session.quality_after else session.quality_before.to_dict()
            ),
            "cleaning": session.to_dict()["cleaning_applied"],
            "confirmed_roles": session.to_dict()["confirmed_roles"],
            "eda": (
                {
                    "summary": session.eda.summary,
                    "numeric_summary": session.eda.numeric_summary.to_dict(orient="records"),
                    "categorical_summary": session.eda.categorical_summary.to_dict(orient="records"),
                    "correlations": session.eda.correlations.to_dict(orient="records"),
                    "outlier_counts": {
                        column: len(values) for column, values in session.eda.outliers.items()
                    },
                    "trends": session.eda.trends,
                    "findings": [finding.to_dict() for finding in session.eda.findings],
                }
                if session.eda
                else None
            ),
            "artifact_keys": sorted(session.artifacts),
        }

    def original_frame(self) -> pd.DataFrame:
        """Return a copy of the preserved original dataset."""
        return self._require_session().record.original_frame.copy(deep=True)

    def original_is_unchanged(self) -> bool:
        """Report whether the preserved original still matches its ingest fingerprint."""
        from hashlib import sha256

        session = self._require_session()
        current_hash = sha256(
            session.record.original_frame.to_csv(index=False).encode("utf-8")
        ).hexdigest()
        return current_hash == session.record.original_hash

    def compare_to_original(self) -> dict[str, Any]:
        """Summarize differences between the original and working dataset."""
        session = self._require_session()
        original = session.record.original_frame
        working = session.record.frame
        return {
            "original_rows": len(original),
            "working_rows": len(working),
            "original_columns": len(original.columns),
            "working_columns": len(working.columns),
            "working_matches_original": original.equals(working),
            "original_preserved": self.original_is_unchanged(),
        }

    def persist_dataset(self, *, table_name: str | None = None) -> str:
        """Store the current working dataset in the local SQLite database."""
        session = self._require_session()
        name = table_name or session.record.dataset_id.replace("-", "_")
        save_dataframe(session.frame, name, DATABASE_PATH)
        return name

    def load_persisted(self, table_name: str) -> pd.DataFrame:
        """Read a previously persisted dataset from local SQLite."""
        return load_dataframe(table_name, DATABASE_PATH)

    def _require_session(self) -> DatasetSession:
        if self.session is None:
            raise RuntimeError("No dataset has been ingested.")
        return self.session
