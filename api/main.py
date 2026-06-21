"""FastAPI application for visionclaw-people.

Thin HTTP transport over the modular recognition core.

Run with:
    uv run uvicorn api.main:app --host 0.0.0.0 --port 8765

Network usage:
    Use your host's host IP (or MagicDNS name) from the phone.
    Example: http://YOUR_HOST_IP:8765
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from api.routes import identify, people
from api.schemas import HealthResponse
from recognition import Identifier
from recognition.config import default_config


app = FastAPI(
    title="VisionClaw People",
    description="Private people recognition service. Modular core usable by VisionClaw, future Meta display glasses, Rokid, etc.",
    version="0.1.0",
)

# CORS is useful during web UI development (Vite on 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production if desired
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(identify.router)
app.include_router(people.router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ident = Identifier()
    people = ident.store.list_people()
    total_embs = sum(len(ident.store.get_embeddings(p.id)) for p in people)
    return HealthResponse(
        status="ok",
        people_count=len(people),
        total_embeddings=total_embs,
    )


@app.get("/v1/config")
def get_config_info() -> dict:
    """Helpful debug info for the operator (not secret)."""
    cfg = default_config
    return {
        "data_dir": str(cfg.data_dir),
        "db_path": str(cfg.db_path),
        "people_dir": str(cfg.people_dir),
        "embeddings_dir": str(cfg.embeddings_dir),
        "default_min_confidence": cfg.default_min_confidence,
    }


# Optional: serve a built frontend from web/dist if it exists.
# This lets you deploy as a single process (uvicorn api.main:app).
web_dist = Path(__file__).parent.parent / "web" / "dist"
if web_dist.exists():
    app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web-ui")


def run() -> None:
    """Entry point for `visionclaw-people` console script."""
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8765, reload=True)


if __name__ == "__main__":
    run()
