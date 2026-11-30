from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import SUPPORTED_INPUT_SUFFIXES


@dataclass(frozen=True)
class LoadedTable:
    """A parsed dataset table with source metadata."""

    name: str
    frame: pd.DataFrame
    source_type: str
    suffix: str


def _source_name(source: Any) -> str:
    name = getattr(source, "name", None)
    if name:
        return Path(str(name)).name
    if isinstance(source, (str, Path)):
        return Path(source).name
    raise ValueError("Dataset source has no usable name.")


def _source_suffix(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_INPUT_SUFFIXES:
        supported = ", ".join(SUPPORTED_INPUT_SUFFIXES)
        raise ValueError(f"Unsupported file type '{suffix}'. Expected {supported}.")
    return suffix


def _source_bytes(source: Any, suffix: str) -> bytes:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file does not exist: {path}")
        return path.read_bytes()

    getvalue = getattr(source, "getvalue", None)
    if callable(getvalue):
        return bytes(getvalue())

    read = getattr(source, "read", None)
    if callable(read):
        value = read()
        if isinstance(value, str):
            return value.encode("utf-8")
        return bytes(value)

    raise TypeError("Dataset source must be a path or an uploaded file-like object.")


def _read_csv(payload: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(BytesIO(payload), encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", payload, 0, len(payload), "unable to decode CSV")


def load_table(source: Any, *, name: str | None = None) -> LoadedTable:
    """Load one CSV or XLSX source into a DataFrame."""
    source_name = name or _source_name(source)
    suffix = _source_suffix(source_name)
    payload = _source_bytes(source, suffix)
    if suffix == ".csv":
        frame = _read_csv(payload)
    else:
        frame = pd.read_excel(BytesIO(payload), engine="openpyxl")
    source_type = "path" if isinstance(source, (str, Path)) else "upload"
    return LoadedTable(
        name=source_name,
        frame=frame,
        source_type=source_type,
        suffix=suffix,
    )


def load_tables(sources: list[Any]) -> list[LoadedTable]:
    """Load several sources while preserving their order."""
    return [load_table(source) for source in sources]
