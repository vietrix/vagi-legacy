"""Legacy base API wrappers."""

from __future__ import annotations

import warnings

warnings.warn(
    "`core.base` is now considered legacy. Prefer `core.embodied` for new development.",
    DeprecationWarning,
    stacklevel=2,
)

from ...base import *  # noqa: F401,F403

