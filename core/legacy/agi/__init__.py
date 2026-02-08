"""Legacy AGI API wrappers."""

from __future__ import annotations

import warnings

warnings.warn(
    "`core.agi` is now considered legacy. Prefer `core.embodied` for new development.",
    DeprecationWarning,
    stacklevel=2,
)

from ...agi import *  # noqa: F401,F403

