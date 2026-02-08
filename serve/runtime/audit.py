"""In-memory runtime audit store for serve API."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import time
from typing import Any, Dict, List


@dataclass
class AuditRecord:
    timestamp: float
    event: Dict[str, Any]


class RuntimeAuditStore:
    def __init__(self, max_records: int = 5000) -> None:
        if max_records <= 0:
            raise ValueError("max_records must be > 0")
        self.max_records = int(max_records)
        self._records: List[AuditRecord] = []
        self._lock = Lock()

    def append(self, event: Dict[str, Any]) -> None:
        record = AuditRecord(timestamp=time(), event=event)
        with self._lock:
            self._records.append(record)
            overflow = len(self._records) - self.max_records
            if overflow > 0:
                self._records = self._records[overflow:]

    def list(self, limit: int | None = None) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._records)
        if limit is not None and limit > 0:
            records = records[-int(limit):]
        return [
            {"timestamp": item.timestamp, **item.event}
            for item in records
        ]

    def clear(self) -> int:
        with self._lock:
            count = len(self._records)
            self._records = []
        return count

    def size(self) -> int:
        with self._lock:
            return len(self._records)
