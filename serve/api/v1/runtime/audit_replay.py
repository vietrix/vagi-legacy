"""GET /v1/runtime/audit/replay."""

from __future__ import annotations

from fastapi import APIRouter, Request

from serve.runtime.errors import error_response

router = APIRouter()


@router.get("/v1/runtime/audit/replay")
async def replay_runtime_audit(
    request: Request,
    limit: int = 100,
    type: str | None = None,
    stateId: str | None = None,
    riskMode: str | None = None,
):
    try:
        store = request.app.state.audit_store
        if limit <= 0:
            limit = 100
        lines = store.replay_lines(
            limit=limit,
            event_type=type,
            state_id=stateId,
            risk_mode=riskMode,
        )
        return {"object": "list", "count": len(lines), "data": lines}
    except Exception as exc:
        return error_response(str(exc), status_code=500, type_name="internal_error")
