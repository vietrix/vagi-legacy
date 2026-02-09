"""Legacy entrypoint kept for compatibility with `uvicorn serve.api:app`."""

from __future__ import annotations

import warnings

from serve.app.main import createApp


warnings.warn(
    "`serve.api` is deprecated. Use `serve.app.main:createApp` instead.",
    DeprecationWarning,
    stacklevel=2,
)

app = createApp()


__all__ = ["app", "createApp"]
