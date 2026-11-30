from dataclasses import dataclass

from src.config import (
    ARTIFACTS_DIR,
    MAX_PREVIEW_ROWS,
    MAX_UPLOAD_BYTES,
    PROJECT_ROOT,
    SUPPORTED_INPUT_SUFFIXES,
)


@dataclass(frozen=True)
class RuntimeSettings:
    """Runtime paths and local limits shared by platform modules."""

    project_root: str
    artifact_root: str
    supported_input_suffixes: tuple[str, ...]
    max_upload_bytes: int
    max_preview_rows: int


def get_settings() -> RuntimeSettings:
    """Return runtime settings rooted at the project directory."""
    return RuntimeSettings(
        project_root=str(PROJECT_ROOT),
        artifact_root=str(ARTIFACTS_DIR),
        supported_input_suffixes=SUPPORTED_INPUT_SUFFIXES,
        max_upload_bytes=MAX_UPLOAD_BYTES,
        max_preview_rows=MAX_PREVIEW_ROWS,
    )
