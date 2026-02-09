"""In-memory runtime audit store for serve API."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import time
from typing import Any, Dict, List, Optional, Tuple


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

    def _filtered_records(
        self,
        *,
        event_type: Optional[str] = None,
        state_id: Optional[str] = None,
        risk_mode: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> List[AuditRecord]:
        with self._lock:
            records = list(self._records)
        if event_type:
            records = [item for item in records if str(item.event.get("type")) == event_type]
        if state_id:
            records = [item for item in records if str(item.event.get("stateId")) == state_id]
        if risk_mode:
            records = [item for item in records if str(item.event.get("riskMode")) == risk_mode]
        if since is not None:
            records = [item for item in records if float(item.timestamp) >= float(since)]
        if until is not None:
            records = [item for item in records if float(item.timestamp) <= float(until)]
        return records

    def list(
        self,
        limit: int | None = None,
        *,
        event_type: Optional[str] = None,
        state_id: Optional[str] = None,
        risk_mode: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        records = self._filtered_records(
            event_type=event_type,
            state_id=state_id,
            risk_mode=risk_mode,
            since=since,
            until=until,
        )
        if limit is not None and limit > 0:
            records = records[-int(limit):]
        return [
            {"timestamp": item.timestamp, **item.event}
            for item in records
        ]

    @staticmethod
    def _normalize_order(order: str) -> str:
        return "asc" if str(order).lower() == "asc" else "desc"

    @staticmethod
    def _parse_cursor(cursor: Optional[str]) -> int:
        if cursor is None:
            return 0
        try:
            value = int(cursor)
        except (TypeError, ValueError):
            return 0
        return max(0, value)

    def paginate(
        self,
        *,
        limit: int = 100,
        cursor: Optional[str] = None,
        order: str = "desc",
        event_type: Optional[str] = None,
        state_id: Optional[str] = None,
        risk_mode: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], int]:
        records = self._filtered_records(
            event_type=event_type,
            state_id=state_id,
            risk_mode=risk_mode,
            since=since,
            until=until,
        )
        total = len(records)
        norm_order = self._normalize_order(order)
        if norm_order == "desc":
            records = list(reversed(records))

        page_size = max(1, int(limit))
        start = self._parse_cursor(cursor)
        if start >= total:
            return [], None, total
        end = min(total, start + page_size)
        page = records[start:end]
        next_cursor = str(end) if end < total else None
        items = [{"timestamp": item.timestamp, **item.event} for item in page]
        return items, next_cursor, total

    def replay_lines(
        self,
        limit: int | None = None,
        *,
        event_type: Optional[str] = None,
        state_id: Optional[str] = None,
        risk_mode: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> List[str]:
        events = self.list(
            limit=limit,
            event_type=event_type,
            state_id=state_id,
            risk_mode=risk_mode,
            since=since,
            until=until,
        )
        return self._format_replay_lines(events)

    @staticmethod
    def _format_replay_lines(events: List[Dict[str, Any]]) -> List[str]:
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
            elif event_type == "chat_completion":
                req_id = item.get("requestId")
                mode = item.get("authenticMode")
                branch = item.get("branch")
                abstained = item.get("abstained")
                abstain_reason = item.get("abstainReason")
                conf = item.get("confidence")
                unc = item.get("uncertainty")
                evidence_score = item.get("evidenceScore")
                cite_ids = item.get("citationIds") or []
                lines.append(
                    "chat_completion "
                    f"req={req_id} mode={mode} branch={branch} abstained={abstained} "
                    f"abstain_reason={abstain_reason} "
                    f"confidence={conf} uncertainty={unc} evidence_score={evidence_score} "
                    f"citations={len(cite_ids)}"
                )
            else:
                lines.append(f"{event_type} state={state_id}")
        return lines

    def replay_page(
        self,
        *,
        limit: int = 100,
        cursor: Optional[str] = None,
        order: str = "desc",
        event_type: Optional[str] = None,
        state_id: Optional[str] = None,
        risk_mode: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
    ) -> Tuple[List[str], Optional[str], int]:
        events, next_cursor, total = self.paginate(
            limit=limit,
            cursor=cursor,
            order=order,
            event_type=event_type,
            state_id=state_id,
            risk_mode=risk_mode,
            since=since,
            until=until,
        )
        return self._format_replay_lines(events), next_cursor, total

    def clear(self) -> int:
        with self._lock:
            count = len(self._records)
            self._records = []
        return count

    def size(self) -> int:
        with self._lock:
            return len(self._records)
