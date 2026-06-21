"""People management endpoints (CRUD + photo upload + test identify).

Used by the web management UI and scripts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel

from api.schemas import (
    PersonResponse,
    EnrollmentResponse,
)
from api.deps import get_identifier
from recognition.models import Person

router = APIRouter(prefix="/v1", tags=["people"])


class PersonUpdate(BaseModel):
    name: Optional[str] = None
    details: Optional[str] = None


def _to_person_response(p: Person) -> PersonResponse:
    return PersonResponse(
        id=p.id,
        name=p.name,
        details=p.details,
        created_at=p.created_at.isoformat() + "Z",
        photo_count=p.photo_count,
    )


@router.get("/people", response_model=list[PersonResponse])
def list_people() -> list[PersonResponse]:
    ident = get_identifier()
    return [_to_person_response(p) for p in ident.store.list_people()]


@router.post("/people", response_model=EnrollmentResponse)
async def create_person(
    name: str = Form(...),
    details: str = Form(""),
    images: list[UploadFile] = File(...),
) -> EnrollmentResponse:
    if not name.strip():
        raise HTTPException(status_code=400, detail="name is required")

    image_bytes_list: list[bytes] = []
    for img in images:
        if img.filename is None:
            continue
        content = await img.read()
        if content:
            image_bytes_list.append(content)

    if not image_bytes_list:
        raise HTTPException(status_code=400, detail="At least one image is required")

    ident = get_identifier()
    result = ident.enroll(name=name.strip(), details=details.strip(), images=image_bytes_list)

    return EnrollmentResponse(
        person=_to_person_response(result.person),
        embeddings_added=result.embeddings_added,
        total_embeddings_for_person=result.total_embeddings_for_person,
    )


@router.get("/people/{person_id}", response_model=PersonResponse)
def get_person(person_id: str) -> PersonResponse:
    ident = get_identifier()
    p = ident.store.get_person(person_id)
    if not p:
        raise HTTPException(status_code=404, detail="Person not found")
    return _to_person_response(p)


@router.patch("/people/{person_id}", response_model=PersonResponse)
def update_person(person_id: str, body: PersonUpdate) -> PersonResponse:
    ident = get_identifier()
    p = ident.store.update_person(person_id, name=body.name, details=body.details)
    if not p:
        raise HTTPException(status_code=404, detail="Person not found")
    return _to_person_response(p)


@router.delete("/people/{person_id}")
def delete_person(person_id: str) -> dict:
    ident = get_identifier()
    ok = ident.store.delete_person(person_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Person not found")
    return {"deleted": True, "id": person_id}


@router.post("/people/{person_id}/photos", response_model=EnrollmentResponse)
async def add_photos(
    person_id: str,
    images: list[UploadFile] = File(...),
) -> EnrollmentResponse:
    image_bytes_list: list[bytes] = []
    for img in images:
        content = await img.read()
        if content:
            image_bytes_list.append(content)

    if not image_bytes_list:
        raise HTTPException(status_code=400, detail="No images provided")

    ident = get_identifier()
    try:
        result = ident.add_photos_to_person(person_id, image_bytes_list)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return EnrollmentResponse(
        person=_to_person_response(result.person),
        embeddings_added=result.embeddings_added,
        total_embeddings_for_person=result.total_embeddings_for_person,
    )


@router.get("/people/{person_id}/photos")
def list_person_photos(person_id: str) -> dict:
    """Return browser-fetchable photo URLs (not raw filesystem paths)."""
    ident = get_identifier()
    paths = ident.store.list_photos(person_id)
    photos = [
        {
            "filename": Path(p).name,
            "url": f"/v1/people/{person_id}/photos/{Path(p).name}",
        }
        for p in paths
    ]
    return {"person_id": person_id, "photos": photos}


@router.get("/people/{person_id}/photos/{filename}")
def get_person_photo(person_id: str, filename: str) -> FileResponse:
    """Serve a single stored photo. Guards against path traversal."""
    ident = get_identifier()
    person_dir = (ident.store.people_dir / person_id).resolve()
    target = (person_dir / filename).resolve()
    # Ensure the resolved path stays inside this person's directory.
    if person_dir not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Photo not found")
    return FileResponse(str(target))
