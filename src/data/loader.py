from pathlib import Path

import pandas as pd


def list_csv_files(directory: str | Path) -> list[Path]:
    """Return CSV files in a directory, sorted by name."""
    path = Path(directory)
    if not path.is_dir():
        raise NotADirectoryError(f"CSV directory does not exist: {path}")
    return sorted(path.glob("*.csv"))


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a single CSV file into a DataFrame."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
    return pd.read_csv(csv_path)


def load_csv_directory(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Load every CSV in a directory using the file stem as the key."""
    return {path.stem: load_csv(path) for path in list_csv_files(directory)}
