"""Protocols / abstract interfaces for the recognition core.

Any implementation (insightface, a local VLM embedder, a remote embedding service, etc.)
can plug in here. This is the key to modularity for future glasses platforms.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np

from .models import Person


@runtime_checkable
class FaceDetector(Protocol):
    """Detects and returns cropped/aligned face images from a raw frame."""

    def detect_faces(self, image: np.ndarray) -> list[np.ndarray]:
        """Return a list of aligned face crops (RGB, suitable for embedding).

        Implementations should return the best / largest faces first.
        Return empty list if no faces are found.
        """
        ...


@runtime_checkable
class Embedder(Protocol):
    """Turns an aligned face crop into a fixed-size embedding vector."""

    embedding_dim: int

    def embed(self, face_crop: np.ndarray) -> np.ndarray:
        """Return a 1D float32 numpy array of shape (embedding_dim,)."""
        ...


@runtime_checkable
class PersonStore(Protocol):
    """Persistent storage for people metadata + their embeddings.

    The store is responsible for:
    - CRUD of Person records
    - Storing and retrieving per-person embedding vectors (numpy arrays)
    - Persisting original (or processed) photos for the management UI
    """

    def create_person(self, name: str, details: str) -> Person:
        ...

    def get_person(self, person_id: str) -> Person | None:
        ...

    def list_people(self) -> list[Person]:
        ...

    def update_person(self, person_id: str, name: str | None = None, details: str | None = None) -> Person | None:
        ...

    def delete_person(self, person_id: str) -> bool:
        ...

    def add_embeddings(self, person_id: str, embeddings: list[np.ndarray]) -> int:
        """Store additional embeddings for a person. Returns number added."""
        ...

    def get_embeddings(self, person_id: str) -> list[np.ndarray]:
        """Return all stored embeddings for a person (may be many if multiple photos)."""
        ...

    def get_all_embeddings(self) -> dict[str, list[np.ndarray]]:
        """Return {person_id: [embeddings...]} for the entire gallery.

        Used by the Identifier for brute-force search. Fine for personal scale (< few hundred people).
        """
        ...

    def add_photo(self, person_id: str, image_bytes: bytes, filename: str | None = None) -> str:
        """Persist a source photo for the person. Returns a photo reference/id."""
        ...

    def list_photos(self, person_id: str) -> list[str]:
        """Return references/paths to stored photos for a person (for UI display)."""
        ...
