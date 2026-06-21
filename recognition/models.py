"""Core data models for the visionclaw-people recognition service.

These are pure data structures with no web or framework dependencies.
They can be used by any future glasses client (VisionClaw, Rokid, Meta display, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import uuid


def new_id() -> str:
    """Generate a short, URL-safe person ID."""
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class Person:
    """A known person in the private gallery."""

    id: str
    name: str
    details: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    photo_count: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "details": self.details,
            "created_at": self.created_at.isoformat() + "Z",
            "photo_count": self.photo_count,
        }


@dataclass(frozen=True)
class Match:
    """A recognition result for a queried frame."""

    person: Person
    confidence: float  # 0.0 - 1.0
    # Bounding box of the detected face in the *query image* pixels: [x1, y1, x2, y2]
    bbox: Optional[list[float]] = None

    def to_dict(self) -> dict:
        d = {
            "person_id": self.person.id,
            "name": self.person.name,
            "details": self.person.details,
            "confidence": round(self.confidence, 4),
        }
        if self.bbox:
            d["bbox"] = [round(v, 1) for v in self.bbox]
        return d


@dataclass
class IdentifyResult:
    """Full response from an identify call."""

    matches: list[Match] = field(default_factory=list)
    no_match: bool = True
    processing_ms: Optional[float] = None
    # Optional: original image dimensions the bboxes are relative to
    image_width: Optional[int] = None
    image_height: Optional[int] = None

    def to_dict(self) -> dict:
        d = {
            "matches": [m.to_dict() for m in self.matches],
            "no_match": self.no_match or len(self.matches) == 0,
            "processing_ms": self.processing_ms,
        }
        if self.image_width and self.image_height:
            d["image_size"] = [self.image_width, self.image_height]
        return d


@dataclass
class EnrollmentResult:
    """Result of enrolling (or re-enrolling) a person."""

    person: Person
    embeddings_added: int
    total_embeddings_for_person: int

    def to_dict(self) -> dict:
        return {
            "person": self.person.to_dict(),
            "embeddings_added": self.embeddings_added,
            "total_embeddings_for_person": self.total_embeddings_for_person,
        }
