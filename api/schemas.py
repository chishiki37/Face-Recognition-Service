"""Pydantic schemas for the HTTP API (thin transport layer)."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class IdentifyRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded JPEG or PNG of the frame")
    min_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=1, le=10)


class MatchResponse(BaseModel):
    person_id: str
    name: str
    details: str
    confidence: float
    # [x1, y1, x2, y2] in pixels of the submitted image. Useful for drawing tags.
    bbox: Optional[list[float]] = None


class IdentifyResponse(BaseModel):
    matches: list[MatchResponse]
    no_match: bool
    processing_ms: Optional[float] = None
    # Original dimensions of the image the bboxes refer to (if available)
    image_size: Optional[list[int]] = None  # [width, height]


class PersonCreate(BaseModel):
    name: str
    details: str = ""


class PersonResponse(BaseModel):
    id: str
    name: str
    details: str
    created_at: str
    photo_count: int


class EnrollmentResponse(BaseModel):
    person: PersonResponse
    embeddings_added: int
    total_embeddings_for_person: int


class HealthResponse(BaseModel):
    status: str = "ok"
    people_count: int
    total_embeddings: int
