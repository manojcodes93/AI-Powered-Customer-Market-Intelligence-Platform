from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any

import pandas as pd


@dataclass
class DatasetRecord:
    """One registered dataset with its immutable original table."""

    dataset_id: str
    name: str
    original_name: str
    frame: pd.DataFrame
    original_frame: pd.DataFrame
    source_type: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)
    original_hash: str = ""

    @property
    def row_count(self) -> int:
        return len(self.frame)

    @property
    def column_count(self) -> int:
        return len(self.frame.columns)


class DatasetRegistry:
    """In-memory registry designed for one active dataset at a time."""

    def __init__(self) -> None:
        self._datasets: dict[str, DatasetRecord] = {}
        self._current_id: str | None = None

    @staticmethod
    def _slug(name: str) -> str:
        slug = "".join(character.lower() if character.isalnum() else "-" for character in name)
        return "-".join(part for part in slug.split("-") if part) or "dataset"

    def _next_id(self, name: str) -> str:
        stem = self._slug(name)
        index = 1
        candidate = f"{stem}-{index:02d}"
        while candidate in self._datasets:
            index += 1
            candidate = f"{stem}-{index:02d}"
        return candidate

    def add(
        self,
        frame: pd.DataFrame,
        *,
        name: str,
        original_name: str | None = None,
        source_type: str = "upload",
        metadata: dict[str, Any] | None = None,
    ) -> DatasetRecord:
        """Register a dataset and make it current."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")
        original = frame.copy(deep=True)
        dataset_id = self._next_id(name)
        record = DatasetRecord(
            dataset_id=dataset_id,
            name=name,
            original_name=original_name or name,
            frame=frame.copy(deep=True),
            original_frame=original,
            source_type=source_type,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
            original_hash=sha256(original.to_csv(index=False).encode("utf-8")).hexdigest(),
        )
        self._datasets[dataset_id] = record
        self._current_id = dataset_id
        return record

    def set_current(self, dataset_id: str) -> DatasetRecord:
        """Select the active dataset."""
        if dataset_id not in self._datasets:
            raise KeyError(f"Unknown dataset id: {dataset_id}")
        self._current_id = dataset_id
        return self._datasets[dataset_id]

    def update_frame(self, dataset_id: str, frame: pd.DataFrame) -> DatasetRecord:
        """Replace the working frame without changing the preserved original."""
        record = self._datasets.get(dataset_id)
        if record is None:
            raise KeyError(f"Unknown dataset id: {dataset_id}")
        record.frame = frame.copy(deep=True)
        return record

    @property
    def current(self) -> DatasetRecord | None:
        """Return the active dataset record, if any."""
        if self._current_id is None:
            return None
        return self._datasets[self._current_id]

    def get(self, dataset_id: str) -> DatasetRecord | None:
        """Return a dataset by id."""
        return self._datasets.get(dataset_id)

    def list(self) -> list[DatasetRecord]:
        """Return all registered datasets in registration order."""
        return list(self._datasets.values())

    def clear(self) -> None:
        """Remove all registered datasets."""
        self._datasets.clear()
        self._current_id = None
