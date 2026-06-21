"""Shared dependencies for the HTTP layer.

The Identifier (and the insightface model it lazily loads) is expensive to build,
so we keep a single process-wide instance. Previously each request constructed a
fresh Identifier, which reloaded the model on every enroll call.
"""

from __future__ import annotations

from recognition import Identifier

_identifier: Identifier | None = None


def get_identifier() -> Identifier:
    global _identifier
    if _identifier is None:
        _identifier = Identifier()
    return _identifier
