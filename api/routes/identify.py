"""POST /v1/identify endpoint.

This is the main endpoint called by VisionClaw (and potentially future glasses bridges)
when Gemini Live emits an `identify_person` tool call.
"""

from __future__ import annotations

import base64
from fastapi import APIRouter, HTTPException

from api.schemas import IdentifyRequest, IdentifyResponse, MatchResponse
from api.deps import get_identifier

router = APIRouter(prefix="/v1", tags=["recognition"])


@router.post("/identify", response_model=IdentifyResponse)
def identify(req: IdentifyRequest) -> IdentifyResponse:
    try:
        image_bytes = base64.b64decode(req.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    ident = get_identifier()
    result = ident.identify(
        image=image_bytes,
        min_confidence=req.min_confidence,
        top_k=req.top_k,
    )

    matches = [
        MatchResponse(
            person_id=m.person.id,
            name=m.person.name,
            details=m.person.details,
            confidence=m.confidence,
            bbox=m.bbox,
        )
        for m in result.matches
    ]

    return IdentifyResponse(
        matches=matches,
        no_match=result.no_match,
        processing_ms=result.processing_ms,
        image_size=[result.image_width, result.image_height] if result.image_width and result.image_height else None,
    )
