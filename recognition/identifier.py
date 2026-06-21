"""High-level Identifier orchestrator.

This is the main class most consumers (HTTP API, future glasses bridges, CLI)
should use. It wires a store + embedder (+ detector) and implements the
gallery matching logic.

Completely independent of any web framework.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .models import Match, IdentifyResult, EnrollmentResult
from .protocols import Embedder, PersonStore
from .store import SQLitePersonStore
from .insightface_embedder import InsightfaceEmbedder
from .config import RecognitionConfig, default_config


class Identifier:
    """Main entry point for enrollment and identification.

    Example direct usage (great for future Rokid / Meta display Python code):

        from visionclaw_people.recognition import Identifier

        ident = Identifier()
        result = ident.identify(jpeg_bytes_from_glasses)
        for m in result.matches:
            print(m.person.name, m.confidence)
    """

    def __init__(
        self,
        store: Optional[PersonStore] = None,
        embedder: Optional[Embedder] = None,
        config: Optional[RecognitionConfig] = None,
    ):
        self.config = config or default_config
        self.store = store or SQLitePersonStore(self.config)
        self.embedder = embedder or InsightfaceEmbedder(self.config)

    # ---------------- Enrollment ----------------

    def enroll(
        self,
        name: str,
        details: str = "",
        images: list[bytes] | None = None,
    ) -> EnrollmentResult:
        """Create a new person (or you can update an existing one) and add photos/embeddings."""
        person = self.store.create_person(name, details)

        added = 0
        if images:
            embeddings: list[np.ndarray] = []
            for img_bytes in images:
                try:
                    embeddings.extend(self._embed_image(img_bytes))
                    # Also persist the photo for the UI / future re-training
                    self.store.add_photo(person.id, img_bytes)
                except Exception:
                    # Continue with other images; log in real impl
                    continue
            if embeddings:
                added = self.store.add_embeddings(person.id, embeddings)

        updated_person = self.store.get_person(person.id) or person
        total_embs = len(self.store.get_embeddings(person.id))

        return EnrollmentResult(
            person=updated_person,
            embeddings_added=added,
            total_embeddings_for_person=total_embs,
        )

    def add_photos_to_person(self, person_id: str, images: list[bytes]) -> EnrollmentResult:
        """Add more reference photos to an existing person (improves robustness)."""
        person = self.store.get_person(person_id)
        if not person:
            raise ValueError(f"Unknown person_id: {person_id}")

        embeddings: list[np.ndarray] = []
        for img_bytes in images:
            try:
                embeddings.extend(self._embed_image(img_bytes))
                self.store.add_photo(person_id, img_bytes)
            except Exception:
                continue

        added = 0
        if embeddings:
            added = self.store.add_embeddings(person_id, embeddings)

        updated = self.store.get_person(person_id)
        total = len(self.store.get_embeddings(person_id))
        return EnrollmentResult(person=updated, embeddings_added=added, total_embeddings_for_person=total)

    def _embed_image(self, img_bytes: bytes) -> list[np.ndarray]:
        """Decode image bytes and return one embedding per detected face."""
        arr = InsightfaceEmbedder.load_image_from_bytes(img_bytes)
        if hasattr(self.embedder, "detect_and_embed"):
            return [emb for emb, _bbox in self.embedder.detect_and_embed(arr)]
        # Generic fallback for non-insightface embedders.
        faces = self.embedder.detect_faces(arr) if hasattr(self.embedder, "detect_faces") else [arr]
        out: list[np.ndarray] = []
        for face in faces:
            emb = self.embedder.embed(face)
            if emb is not None and np.linalg.norm(emb) > 0.1:
                out.append(emb)
        return out

    # ---------------- Identification ----------------

    def identify(
        self,
        image: bytes,
        min_confidence: float | None = None,
        top_k: int | None = None,
    ) -> IdentifyResult:
        """Identify the person(s) in a single frame (JPEG/PNG bytes).

        Returns matches with bounding boxes (from the query image) so the UI
        can draw tags / highlights. Supports multiple faces.
        """
        start = time.perf_counter()
        min_conf = min_confidence if min_confidence is not None else self.config.default_min_confidence
        k = top_k if top_k is not None else self.config.top_k

        try:
            arr = InsightfaceEmbedder.load_image_from_bytes(image)
            h, w = arr.shape[:2]
        except Exception:
            return IdentifyResult(no_match=True, processing_ms=(time.perf_counter() - start) * 1000)

        # One detection pass yields (embedding, bbox) per face. This is both
        # faster and correct — no re-detection on tight crops.
        try:
            if hasattr(self.embedder, "detect_and_embed"):
                faces_for_matching = self.embedder.detect_and_embed(arr)
            else:
                crops = self.embedder.detect_faces(arr) if hasattr(self.embedder, "detect_faces") else [arr]
                faces_for_matching = [(self.embedder.embed(c), None) for c in crops]
        except Exception:
            faces_for_matching = []

        if not faces_for_matching:
            return IdentifyResult(no_match=True, processing_ms=(time.perf_counter() - start) * 1000, image_width=w, image_height=h)

        gallery = self.store.get_all_embeddings()
        if not gallery:
            return IdentifyResult(no_match=True, processing_ms=(time.perf_counter() - start) * 1000, image_width=w, image_height=h)

        matches: list[Match] = []

        for query_emb, bbox in faces_for_matching:
            if query_emb is None or np.linalg.norm(query_emb) < 0.1:
                continue

            best_pid = None
            best_sim = -1.0
            for pid, embs in gallery.items():
                if not embs:
                    continue
                sims = [self._cosine(query_emb, e) for e in embs]
                sim = max(sims)
                if sim > best_sim:
                    best_sim = sim
                    best_pid = pid

            if best_pid and best_sim >= min_conf:
                person = self.store.get_person(best_pid)
                if person:
                    matches.append(Match(person=person, confidence=float(best_sim), bbox=bbox))

        # Sort by confidence and limit
        matches.sort(key=lambda m: m.confidence, reverse=True)
        matches = matches[:k]

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = IdentifyResult(
            matches=matches,
            no_match=len(matches) == 0,
            processing_ms=elapsed_ms,
            image_width=w,
            image_height=h,
        )
        return result

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity for L2-normalized embeddings (insightface normed_embedding)."""
        # Both should already be normalized, but be safe
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)
