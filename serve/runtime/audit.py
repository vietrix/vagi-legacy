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

    def replay_lines(self, limit: int | None = None) -> List[str]:
        events = self.list(limit=limit)
        lines: List[str] = []
        for item in events:
            event_type = str(item.get("type", "unknown"))
            state_id = item.get("stateId")
            if event_type == "core_step":
                action = item.get("actionType")
                timestep = item.get("timestep")
                lines.append(f"{event_type} state={state_id} timestep={timestep} action={action}")
            elif event_type == "core_plan":
                action = item.get("action")
                mode = item.get("riskMode")
                stop = item.get("stopReason")
                lines.append(f"{event_type} state={state_id} risk={mode} action={action} stop={stop}")
            else:
                lines.append(f"{event_type} state={state_id}")
        return lines

    def clear(self) -> int:
        with self._lock:
            count = len(self._records)
            self._records = []
        return count

    def size(self) -> int:
        with self._lock:
            return len(self._records)
