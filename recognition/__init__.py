"""visionclaw-people recognition core.

This package is intentionally free of FastAPI, uvicorn, or any web framework.
It is the reusable heart that can be imported by:

- The current VisionClaw iOS/Android + Gemini Live integration (via the HTTP API in api/)
- Future direct Python clients for Meta display / Rokid / other glasses
- OpenClaw skills
- Test scripts, bulk importers, etc.

Public surface:
    from visionclaw_people.recognition import (
        Identifier,
        Person,
        Match,
        IdentifyResult,
        PersonStore,
        Embedder,
    )
"""

from .models import Person, Match, IdentifyResult, EnrollmentResult
from .protocols import FaceDetector, Embedder, PersonStore
from .identifier import Identifier
from .store import SQLitePersonStore

__all__ = [
    "Person",
    "Match",
    "IdentifyResult",
    "EnrollmentResult",
    "FaceDetector",
    "Embedder",
    "PersonStore",
    "Identifier",
    "SQLitePersonStore",
]
