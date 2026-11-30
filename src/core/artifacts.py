import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ARTIFACTS_DIR

ARTIFACT_ROOT = ARTIFACTS_DIR


def artifact_path(
    name: str,
    *,
    subdirectory: str | None = None,
    root: Path = ARTIFACT_ROOT,
) -> Path:
    """Return a local artifact path and create its parent directory."""
    path = root / subdirectory / name if subdirectory else root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_json(
    data: dict[str, Any],
    name: str,
    *,
    subdirectory: str | None = None,
    root: Path = ARTIFACT_ROOT,
) -> Path:
    """Write JSON data to the local artifact directory."""
    path = artifact_path(name, subdirectory=subdirectory, root=root)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


def load_json(path: str | Path) -> dict[str, Any]:
    """Read JSON data from a local artifact file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_dataframe(
    frame: pd.DataFrame,
    name: str,
    *,
    subdirectory: str | None = None,
    root: Path = ARTIFACT_ROOT,
) -> Path:
    """Write a DataFrame as CSV to the local artifact directory."""
    path = artifact_path(name, subdirectory=subdirectory, root=root)
    frame.to_csv(path, index=False)
    return path
