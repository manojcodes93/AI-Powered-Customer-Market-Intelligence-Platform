from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel


class ApplicationCategory(str, Enum):
    """High-level family of an application."""

    AUTOMATIC = "automatic"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    SEGMENTATION = "segmentation"
    ANOMALY = "anomaly"
    FORECASTING = "forecasting"
    CHURN = "churn"
    TEXT = "text"


class ApplicationStatus(str, Enum):
    """Compatibility state for one application and dataset."""

    READY = "ready"
    LIMITED = "limited"
    NEEDS_INFORMATION = "needs_information"
    UNSUPPORTED = "unsupported"


class ExecutionStatus(str, Enum):
    """Outcome of an execution attempt."""

    SUCCESS = "success"
    BLOCKED = "blocked"
    ERROR = "error"


class ApplicationSpec(BaseModel):
    """Declarative contract for one predefined application."""

    id: str
    name: str
    category: ApplicationCategory
    purpose: str
    min_rows: int = 10
    min_columns: int = 0
    min_numeric_features: int = 0
    min_text_columns: int = 0
    requires_target: bool = False
    requires_datetime: bool = False
    requires_confirmed_features: bool = False
    requires_binary_target: bool = False
    requires_approval: bool = False
    is_model_based: bool = False
    metrics: list[str] = []
    limitations: list[str] = []
    implementation_status: Literal["implemented", "partial", "placeholder"] = "implemented"
    algorithm: str = ""
    baseline_strategy: str = ""
    input_roles: list[str] = []
    output_artifacts: list[str] = []
    execution_note: str = ""


class CompatibilityResult(BaseModel):
    """Deterministic explanation of why an application fits a dataset."""

    application_id: str
    status: ApplicationStatus
    score: float
    reasons: list[str] = []
    missing: list[str] = []
    needs_confirmation: list[str] = []
    warnings: list[str] = []
    fingerprint: str = ""


class ApplicationApproval(BaseModel):
    """Explicit owner approvals required before execution."""

    application_approved: bool = False
    target_confirmed: bool = False
    features_confirmed: bool = False
    model_training_approved: bool = False


class ExecutionResult(BaseModel):
    """Aggregate metrics, artifacts, and messages from one execution attempt."""

    application_id: str
    status: ExecutionStatus
    metrics: dict[str, Any] = {}
    artifacts: dict[str, Any] = {}
    messages: list[str] = []
    interpretation: dict[str, Any] = {}
