"""SQLite + filesystem backed PersonStore implementation.

Designed to be simple, portable, and inspectable.
- Metadata in SQLite
- Photos saved under data/people/{id}/
- Embeddings saved as .npy files under data/embeddings/ (one per photo/enrollment)

This store knows nothing about FastAPI or HTTP.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime

import numpy as np

from .models import Person, new_id
from .protocols import PersonStore
from .config import RecognitionConfig, default_config


class SQLitePersonStore(PersonStore):
    def __init__(self, config: RecognitionConfig | None = None):
        self.config = config or default_config
        self.db_path = self.config.db_path
        self.people_dir = self.config.people_dir
        self.embeddings_dir = self.config.embeddings_dir

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS people (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                details TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                photo_count INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS photos (
                id TEXT PRIMARY KEY,
                person_id TEXT NOT NULL,
                filename TEXT,
                stored_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(person_id) REFERENCES people(id) ON DELETE CASCADE
            )
        """)
        self._conn.commit()

    # --- Person CRUD ---

    def create_person(self, name: str, details: str = "") -> Person:
        person_id = new_id()
        now = datetime.utcnow().isoformat() + "Z"
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO people (id, name, details, created_at, photo_count) VALUES (?, ?, ?, ?, 0)",
            (person_id, name, details, now),
        )
        self._conn.commit()
        return Person(id=person_id, name=name, details=details, created_at=datetime.fromisoformat(now.rstrip("Z")), photo_count=0)

    def get_person(self, person_id: str) -> Person | None:
        cur = self._conn.cursor()
        row = cur.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
        if not row:
            return None
        return self._row_to_person(row)

    def list_people(self) -> list[Person]:
        cur = self._conn.cursor()
        rows = cur.execute("SELECT * FROM people ORDER BY created_at DESC").fetchall()
        return [self._row_to_person(r) for r in rows]

    def update_person(self, person_id: str, name: str | None = None, details: str | None = None) -> Person | None:
        person = self.get_person(person_id)
        if not person:
            return None

        new_name = name if name is not None else person.name
        new_details = details if details is not None else person.details

        cur = self._conn.cursor()
        cur.execute(
            "UPDATE people SET name = ?, details = ? WHERE id = ?",
            (new_name, new_details, person_id),
        )
        self._conn.commit()
        return self.get_person(person_id)

    def delete_person(self, person_id: str) -> bool:
        # Best effort cleanup of on-disk data
        person_dir = self.people_dir / person_id
        if person_dir.exists():
            for f in person_dir.glob("*"):
                f.unlink(missing_ok=True)
            person_dir.rmdir()

        # Delete embedding files
        for emb_file in self.embeddings_dir.glob(f"{person_id}_*.npy"):
            emb_file.unlink(missing_ok=True)

        cur = self._conn.cursor()
        cur.execute("DELETE FROM people WHERE id = ?", (person_id,))
        deleted = cur.rowcount > 0
        # Clean up photo rows too (no ON DELETE CASCADE without PRAGMA foreign_keys).
        cur.execute("DELETE FROM photos WHERE person_id = ?", (person_id,))
        self._conn.commit()
        return deleted

    # --- Embeddings ---

    def add_embeddings(self, person_id: str, embeddings: list[np.ndarray]) -> int:
        if not embeddings:
            return 0

        person = self.get_person(person_id)
        if not person:
            raise ValueError(f"Person {person_id} does not exist")

        # Use a monotonically increasing index so re-enrollment never overwrites
        # an existing embedding file (len(existing) could collide after deletes).
        existing = list(self.embeddings_dir.glob(f"{person_id}_*.npy"))
        next_idx = 0
        for p in existing:
            try:
                next_idx = max(next_idx, int(p.stem.split("_")[-1]) + 1)
            except ValueError:
                continue

        added = 0
        for emb in embeddings:
            path = self.embeddings_dir / f"{person_id}_{next_idx}.npy"
            np.save(path, emb.astype(np.float32))
            next_idx += 1
            added += 1

        # NOTE: photo_count is managed by add_photo (one per source photo). We
        # intentionally do not bump it here — a single photo can yield several
        # embeddings (e.g. a group shot), so embeddings != photos.
        return added

    def get_embeddings(self, person_id: str) -> list[np.ndarray]:
        embs: list[np.ndarray] = []
        for path in sorted(self.embeddings_dir.glob(f"{person_id}_*.npy")):
            embs.append(np.load(path))
        return embs

    def get_all_embeddings(self) -> dict[str, list[np.ndarray]]:
        result: dict[str, list[np.ndarray]] = {}
        for path in self.embeddings_dir.glob("*.npy"):
            pid = path.stem.split("_")[0]
            if pid not in result:
                result[pid] = []
            result[pid].append(np.load(path))
        return result

    # --- Photos (for the management UI) ---

    def add_photo(self, person_id: str, image_bytes: bytes, filename: str | None = None) -> str:
        person_dir = self.people_dir / person_id
        person_dir.mkdir(parents=True, exist_ok=True)

        ts = int(time.time() * 1000)
        safe_name = filename or f"photo_{ts}.jpg"
        path = person_dir / safe_name
        path.write_bytes(image_bytes)

        photo_id = new_id()
        now = datetime.utcnow().isoformat() + "Z"
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO photos (id, person_id, filename, stored_path, created_at) VALUES (?, ?, ?, ?, ?)",
            (photo_id, person_id, safe_name, str(path), now),
        )
        # Also bump photo_count on the person record
        cur.execute(
            "UPDATE people SET photo_count = photo_count + 1 WHERE id = ?",
            (person_id,),
        )
        self._conn.commit()
        return photo_id

    def list_photos(self, person_id: str) -> list[str]:
        """Return list of filesystem paths (as strings) for display in UI."""
        person_dir = self.people_dir / person_id
        if not person_dir.exists():
            return []
        return sorted(str(p) for p in person_dir.iterdir() if p.is_file())

    # --- Helpers ---

    def _row_to_person(self, row: sqlite3.Row) -> Person:
        created = datetime.fromisoformat(row["created_at"].rstrip("Z"))
        return Person(
            id=row["id"],
            name=row["name"],
            details=row["details"] or "",
            created_at=created,
            photo_count=row["photo_count"],
        )

    def close(self) -> None:
        self._conn.close()
