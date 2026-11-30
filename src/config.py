from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_ROOT / "raw"
PROCESSED_DATA_DIR = DATA_ROOT / "processed"
INTEGRATION_DATA_DIR = DATA_ROOT / "integration"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATABASE_PATH = PROCESSED_DATA_DIR / "marketmind.db"

SUPPORTED_INPUT_SUFFIXES = (".csv", ".xlsx")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PREVIEW_ROWS = 1000


def ensure_local_directories() -> None:
    """Create local-only data and artifact directories when missing."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        INTEGRATION_DATA_DIR,
        ARTIFACTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
