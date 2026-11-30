from pathlib import Path

import pandas as pd

from src.config import SUPPORTED_INPUT_SUFFIXES


def list_data_files(directory: str | Path) -> list[Path]:
    """Return supported dataset files in a directory, sorted by name."""
    path = Path(directory)
    if not path.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {path}")
    files = [
        item
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in SUPPORTED_INPUT_SUFFIXES
    ]
    return sorted(files)


def list_csv_files(directory: str | Path) -> list[Path]:
    """Return CSV files in a directory, sorted by name."""
    path = Path(directory)
    if not path.is_dir():
        raise NotADirectoryError(f"CSV directory does not exist: {path}")
    return sorted(path.glob("*.csv"))


def load_data_file(path: str | Path) -> pd.DataFrame:
    """Load one supported dataset file into a DataFrame."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix == ".xlsx":
        return pd.read_excel(file_path, engine="openpyxl")
    supported = ", ".join(SUPPORTED_INPUT_SUFFIXES)
    raise ValueError(f"Unsupported file type '{suffix}'. Expected {supported}.")


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a single CSV file into a DataFrame."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
    return pd.read_csv(csv_path)


def load_data_directory(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Load every supported file in a directory using the file stem as the key."""
    return {path.stem: load_data_file(path) for path in list_data_files(directory)}


def load_csv_directory(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Load every CSV in a directory using the file stem as the key."""
    return {path.stem: load_csv(path) for path in list_csv_files(directory)}
