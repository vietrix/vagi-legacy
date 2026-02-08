"""POST /v1/runtime/audit/clear."""

from __future__ import annotations

from fastapi import APIRouter, Request

from serve.runtime.errors import error_response

router = APIRouter()


@router.post("/v1/runtime/audit/clear")
async def clear_runtime_audit(request: Request):
    try:
        store = request.app.state.audit_store
        deleted = store.clear()
        return {"cleared": True, "deleted": int(deleted)}
    except Exception as exc:
        return error_response(str(exc), status_code=500, type_name="internal_error")
