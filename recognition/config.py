"""Lightweight config for the recognition core.

Data layout (override via env or constructor args):
  data/
    people/           # original / uploaded photos per person
      {person_id}/photo_xxx.jpg
    embeddings/       # precomputed vectors (numpy .npy)
      {person_id}_0.npy
      ...
    visionclaw_people.sqlite
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass


@dataclass
class RecognitionConfig:
    data_dir: Path = Path("data")
    db_path: Path | None = None
    people_dir: Path | None = None
    embeddings_dir: Path | None = None

    # Similarity / matching
    default_min_confidence: float = 0.62
    top_k: int = 3

    # Insightface model (small and fast for personal use)
    insightface_model_name: str = "buffalo_l"  # good accuracy/speed balance
    insightface_providers: list[str] | None = None  # e.g. ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def __post_init__(self):
        base = self.data_dir
        base.mkdir(parents=True, exist_ok=True)

        if self.db_path is None:
            self.db_path = base / "visionclaw_people.sqlite"
        if self.people_dir is None:
            self.people_dir = base / "people"
            self.people_dir.mkdir(exist_ok=True)
        if self.embeddings_dir is None:
            self.embeddings_dir = base / "embeddings"
            self.embeddings_dir.mkdir(exist_ok=True)

    @classmethod
    def from_env(cls) -> RecognitionConfig:
        data_dir = Path(os.getenv("VISIONCLAW_PEOPLE_DATA", "data"))
        return cls(data_dir=data_dir)


# Default global config instance (can be overridden in tests or when embedding the core)
default_config = RecognitionConfig()
