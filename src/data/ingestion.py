import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from src.config import MAX_UPLOAD_BYTES, SUPPORTED_INPUT_SUFFIXES


@dataclass(frozen=True)
class LoadedTable:
    """A parsed dataset table with source metadata."""

    name: str
    frame: pd.DataFrame
    source_type: str
    suffix: str
    metadata: dict[str, Any] = field(default_factory=dict)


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


def _source_bytes(source: Any) -> bytes:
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


def _decode_text(payload: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return payload.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", payload, 0, len(payload), "unable to decode CSV")


def _duplicate_headers(headers: list[Any]) -> list[str]:
    normalized = [str(value).strip().lower() if value is not None else "" for value in headers]
    seen: set[str] = set()
    duplicates: list[str] = []
    for original, value in zip(headers, normalized):
        if value and value in seen and str(original) not in duplicates:
            duplicates.append(str(original))
        seen.add(value)
    return duplicates


def _looks_like_data(value: Any) -> bool:
    text = str(value).strip()
    if not text:
        return False
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return True
    if re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", text):
        return True
    return False


def _read_csv(payload: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not payload.strip():
        raise ValueError("CSV file is empty.")
    text, encoding = _decode_text(payload)
    reader = csv.reader(io.StringIO(text))
    try:
        headers = next(reader)
    except StopIteration:
        raise ValueError("CSV file is empty.") from None
    if not headers or all(not value.strip() for value in headers):
        raise ValueError("CSV file has no header row.")

    duplicates = _duplicate_headers(headers)
    if duplicates:
        raise ValueError(f"Duplicate column names: {', '.join(duplicates)}.")

    first_row = next(reader, None)
    if (
        first_row
        and len(first_row) == len(headers)
        and len(headers) > 1
        and all(_looks_like_data(value) for value in headers)
        and all(_looks_like_data(value) for value in first_row)
    ):
        raise ValueError("CSV appears to have no header row; first row contains data values.")

    try:
        frame = pd.read_csv(io.BytesIO(payload), encoding=encoding)
    except pd.errors.EmptyDataError:
        raise ValueError("CSV file is empty.") from None
    return frame, {"encoding": encoding, "header_count": len(headers)}


def _read_xlsx(payload: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        sheet_names = list(workbook.sheetnames)
        if len(sheet_names) != 1:
            raise ValueError(
                "XLSX workbooks must contain exactly one sheet for single-dataset ingestion; "
                f"found {len(sheet_names)}."
            )
        sheet = workbook[sheet_names[0]]
        first_row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), None)
        if first_row is None or all(value is None or not str(value).strip() for value in first_row):
            raise ValueError("XLSX sheet has no header row.")
        duplicates = _duplicate_headers(list(first_row))
        if duplicates:
            raise ValueError(f"Duplicate column names: {', '.join(duplicates)}.")
    finally:
        workbook.close()

    frame = pd.read_excel(io.BytesIO(payload), engine="openpyxl", sheet_name=sheet_names[0])
    return frame, {"sheet": sheet_names[0], "header_count": len(first_row)}


def load_table(source: Any, *, name: str | None = None) -> LoadedTable:
    """Load one CSV or single-sheet XLSX source into a DataFrame."""
    source_name = name or _source_name(source)
    suffix = _source_suffix(source_name)
    payload = _source_bytes(source)
    if not payload:
        raise ValueError("Dataset file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise ValueError(f"Dataset file exceeds the {limit_mb} MB upload limit.")
    if suffix == ".csv":
        frame, metadata = _read_csv(payload)
        metadata["size_bytes"] = len(payload)
    else:
        frame, metadata = _read_xlsx(payload)
        metadata["size_bytes"] = len(payload)
    source_type = "path" if isinstance(source, (str, Path)) else "upload"
    return LoadedTable(
        name=source_name,
        frame=frame,
        source_type=source_type,
        suffix=suffix,
        metadata=metadata,
    )


def load_tables(sources: list[Any]) -> list[LoadedTable]:
    """Load several sources while preserving their order."""
    return [load_table(source) for source in sources]
