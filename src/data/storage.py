import re
import sqlite3
from pathlib import Path

import pandas as pd

_TABLE_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VALID_IF_EXISTS = {"replace", "append", "fail"}


def _validated_table_name(table_name: str) -> str:
    if not _TABLE_NAME_PATTERN.match(table_name):
        raise ValueError(f"Invalid table name: {table_name}")
    return table_name


def _connection(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def save_dataframe(
    frame: pd.DataFrame,
    table_name: str,
    db_path: str | Path,
    *,
    if_exists: str = "replace",
) -> None:
    """Write a DataFrame to a SQLite table."""
    name = _validated_table_name(table_name)
    if if_exists not in _VALID_IF_EXISTS:
        raise ValueError(f"if_exists must be one of {sorted(_VALID_IF_EXISTS)}")
    with _connection(db_path) as connection:
        frame.to_sql(name, connection, if_exists=if_exists, index=False)


def load_dataframe(table_name: str, db_path: str | Path) -> pd.DataFrame:
    """Read a SQLite table into a DataFrame."""
    name = _validated_table_name(table_name)
    with _connection(db_path) as connection:
        return pd.read_sql_query(f'SELECT * FROM "{name}"', connection)


def list_tables(db_path: str | Path) -> list[str]:
    """List user-created tables in a SQLite database."""
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [row[0] for row in rows]
