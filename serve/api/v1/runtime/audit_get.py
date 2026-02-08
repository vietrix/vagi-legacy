"""GET /v1/runtime/audit."""

from __future__ import annotations

from fastapi import APIRouter, Request

from serve.runtime.errors import error_response

router = APIRouter()


@router.get("/v1/runtime/audit")
async def get_runtime_audit(
    request: Request,
    limit: int = 100,
    cursor: str | None = None,
    order: str = "desc",
    type: str | None = None,
    stateId: str | None = None,
    riskMode: str | None = None,
    since: float | None = None,
    until: float | None = None,
):
    try:
        store = request.app.state.audit_store
        if limit <= 0:
            limit = 100
        events, next_cursor, total = store.paginate(
            limit=limit,
            cursor=cursor,
            order=order,
            event_type=type,
            state_id=stateId,
            risk_mode=riskMode,
            since=since,
            until=until,
        )
        return {
            "object": "list",
            "count": len(events),
            "total": int(total),
            "cursor": cursor,
            "nextCursor": next_cursor,
            "order": "asc" if str(order).lower() == "asc" else "desc",
            "data": events,
        }
    except Exception as exc:
        return error_response(str(exc), status_code=500, type_name="internal_error")
