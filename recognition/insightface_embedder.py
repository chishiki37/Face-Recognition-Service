"""Insightface-based detector + embedder implementation.

This is the recommended high-quality implementation for personal-scale galleries.
It provides both face detection + high quality 512-dim embeddings in one package.

Install with:
    uv pip install -e ".[recognition]"
or
    pip install "visionclaw-people[recognition]"
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
import io

from .protocols import FaceDetector, Embedder
from .config import RecognitionConfig, default_config


class InsightfaceEmbedder(FaceDetector, Embedder):
    """Wrapper around insightface FaceAnalysis.

    Satisfies both FaceDetector and Embedder protocols.
    On first use it lazy-loads the model (can take a few seconds).
    """

    def __init__(self, config: RecognitionConfig | None = None):
        self.config = config or default_config
        self._app: Any | None = None
        self._using_gpu = False
        self.embedding_dim = 512  # buffalo_l default

    # Images smaller than this on their longest side are padded + upscaled before
    # detection. The detector misses very small / pre-cropped faces otherwise.
    _MIN_DETECT_SIZE = 320
    _UPSCALE_TARGET = 640

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return

        try:
            import insightface
            from insightface.app import FaceAnalysis
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "insightface is not installed. "
                "Install with: pip install 'visionclaw-people[recognition]' "
                "or uv pip install insightface onnxruntime-gpu"
            ) from e

        providers = self.config.insightface_providers
        if providers is None:
            # Prefer CUDA if available, otherwise fall back to CPU.
            # Only request providers that are actually available so onnxruntime
            # doesn't emit confusing "provider not available" warnings on every load.
            available = set(ort.get_available_providers())
            preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]

        self._using_gpu = "CUDAExecutionProvider" in providers

        self._app = FaceAnalysis(
            name=self.config.insightface_model_name,
            providers=providers,
        )
        # ctx_id=0 uses the first GPU; ctx_id=-1 forces CPU. Match what we resolved
        # above so a CPU-only host doesn't try (and warn about) a missing GPU.
        ctx_id = 0 if self._using_gpu else -1
        self._app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    def detect_faces(self, image: np.ndarray) -> list[np.ndarray]:
        """Detect faces and return aligned RGB crops ready for embedding."""
        self._ensure_loaded()
        faces = self._app.get(image)
        if not faces:
            return []

        crops: list[np.ndarray] = []
        for face in faces:
            if hasattr(face, "normed_embedding") or hasattr(face, "embedding"):
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                h, w = image.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = image[y1:y2, x1:x2]
                if crop.size > 0:
                    crops.append(crop)
        return crops or []

    def get_detections(self, image: np.ndarray) -> list:
        """Return raw insightface Face objects (with .bbox, .normed_embedding, etc.)."""
        self._ensure_loaded()
        try:
            return self._app.get(image) or []
        except Exception:
            return []

    def _detect(self, image: np.ndarray) -> list:
        """Run detection once, handling small / tightly-cropped faces.

        The detector misses faces that fill the whole frame (no margin) or are
        very small. For small images we add a border then upscale, which gives
        the detector the context it needs. Bounding boxes are mapped back to the
        original image's pixel space so they stay correct.
        """
        self._ensure_loaded()
        h, w = image.shape[:2]
        longest = max(h, w)

        border = 0
        scale = 1.0
        img = image
        if 0 < longest < self._MIN_DETECT_SIZE:
            # 25% border on every side gives a tight crop the margin it needs.
            border = int(round(longest * 0.25))
            padded = Image.fromarray(np.asarray(image))
            from PIL import ImageOps
            padded = ImageOps.expand(padded, border=border, fill=(0, 0, 0))
            pw, ph = padded.size
            scale = self._UPSCALE_TARGET / max(pw, ph)
            img = np.array(padded.resize((int(round(pw * scale)), int(round(ph * scale))), Image.BILINEAR))

        try:
            faces = self._app.get(img) or []
        except Exception:
            return []

        # Map bbox back to original coords: undo scale, then undo the border offset.
        if border or scale != 1.0:
            for f in faces:
                if getattr(f, "bbox", None) is not None:
                    f.bbox = f.bbox / scale - border
        return faces

    def detect_and_embed(self, image: np.ndarray) -> list[tuple[np.ndarray, list[float] | None]]:
        """Detect every face and return (embedding, bbox) pairs in a single pass.

        This is the correct way to embed: insightface produces the aligned
        embedding *and* the bbox together. Re-running detection on a tight crop
        (the previous approach) usually fails and yields a useless zero vector.

        Bbox is [x1, y1, x2, y2] in the original image's pixel coordinates.
        """
        results: list[tuple[np.ndarray, list[float] | None]] = []
        for f in self._detect(image):
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                continue
            emb = np.asarray(emb, dtype=np.float32)
            if np.linalg.norm(emb) < 0.1:
                continue
            bbox = getattr(f, "bbox", None)
            bbox_list = [float(x) for x in bbox] if bbox is not None else None
            results.append((emb, bbox_list))
        return results

    def embed(self, face_crop: np.ndarray) -> np.ndarray:
        """Embed a single image, returning the largest face's 512-dim vector.

        Prefer detect_and_embed() when you have a full frame. This helper exists
        for the Embedder protocol and falls back to a zero vector if no face is
        found (callers filter zero vectors out).
        """
        pairs = self.detect_and_embed(face_crop)
        if not pairs:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        # Largest bbox area first, so a stray small detection doesn't win.
        pairs.sort(
            key=lambda p: ((p[1][2] - p[1][0]) * (p[1][3] - p[1][1])) if p[1] else 0.0,
            reverse=True,
        )
        return pairs[0][0]

    @staticmethod
    def load_image_from_bytes(data: bytes) -> np.ndarray:
        """Convenience: bytes (JPEG/PNG) → RGB numpy array for detect/embed."""
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return np.array(img)
