"""Virtual Try-On job creation, status polling, protected result delivery, and direct POST /try-on."""

from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
import httpx
from pymongo.database import Database

from app.core.security import get_current_user, get_db_dependency
from app.schemas.tryon import (
    TryOnGenerateResponse,
    TryOnHistoryItemResponse,
    TryOnJobStatusResponse,
)
from app.services.tryon_service import (
    cancel_tryon_job_for_user,
    create_and_enqueue_direct_tryon_job,
    create_and_enqueue_tryon_job,
    delete_user_tryon_history_item,
    get_ephemeral_png,
    get_tryon_job_for_user,
    get_user_tryon_history,
)

router = APIRouter(prefix="/api/tryon", tags=["Virtual Try-On"])
direct_router = APIRouter(tags=["Direct Virtual Try-On"])


def _serve_tryon_result(db: Database, job_id: str, user_id: str):
    job = get_tryon_job_for_user(db, job_id, user_id)
    if job.get("status") != "Completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Try-on result is not ready (status: {job.get('status')}).",
        )
    mem_png = get_ephemeral_png(job_id)
    if mem_png is not None:
        return Response(
            content=mem_png,
            media_type="image/png",
            headers={
                "Content-Disposition": f'inline; filename="tryon-{job_id}.png"',
                "Cache-Control": "private, no-store",
            },
        )
    result_path = job.get("result_image_path")
    if result_path and Path(result_path).is_file():
        return FileResponse(
            path=result_path,
            media_type="image/png",
            filename=f"marketplace-tryon-{job_id}.png",
            headers={"Cache-Control": "private, max-age=3600"},
        )
    cloud_url = job.get("result_cloud_url")
    if cloud_url:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            resp = client.get(cloud_url)
            if resp.status_code == 200:
                return Response(
                    content=resp.content,
                    media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"},
                )

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Generated result image not found.")


@direct_router.post("/try-on", response_model=TryOnGenerateResponse, status_code=status.HTTP_202_ACCEPTED)
async def direct_tryon(
    request: Request,
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: str = Form("auto"),
    photo_type: str = Form("flat-lay"),
    num_timesteps: int = Form(20),
    seed: int = Form(42),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    """Direct two-image Virtual Try-On endpoint (job-based polling, zero disk storage, 10 MB limit)."""
    person_bytes = await person.read()
    garment_bytes = await garment.read()
    client_ip = request.client.host if request.client else ""
    return await create_and_enqueue_direct_tryon_job(
        db,
        user=current_user,
        person_bytes=person_bytes,
        garment_bytes=garment_bytes,
        category=category,
        photo_type=photo_type,
        num_timesteps=num_timesteps,
        seed=seed,
        client_ip=client_ip,
    )


@direct_router.get("/try-on/jobs/{job_id}", response_model=TryOnJobStatusResponse)
def get_direct_job_status(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return get_tryon_job_for_user(db, job_id, current_user["id"])


@direct_router.post("/try-on/jobs/{job_id}/cancel", response_model=TryOnJobStatusResponse)
def cancel_direct_job(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return cancel_tryon_job_for_user(db, job_id, current_user["id"])


@direct_router.get("/try-on/result/{job_id}")
def get_direct_tryon_result(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
):
    return _serve_tryon_result(db, job_id, current_user["id"])


@router.post("/generate", response_model=TryOnGenerateResponse, status_code=status.HTTP_202_ACCEPTED)
async def generate_tryon(
    request: Request,
    product_id: str = Form(...),
    person_image: UploadFile = File(...),
    mode: str = Form("fast"),
    seed: int = Form(42),
    save_to_history: bool = Form(False),
    retain_person_image: bool = Form(False),
    remote_consent: bool = Form(False),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    payload = await person_image.read()
    client_ip = request.client.host if request.client else ""
    return await create_and_enqueue_tryon_job(
        db,
        user=current_user,
        product_id=product_id,
        person_bytes=payload,
        mode=mode,
        seed=seed,
        save_to_history=save_to_history,
        retain_person_image=retain_person_image,
        remote_consent=remote_consent,
        client_ip=client_ip,
    )


@router.get("/jobs/{job_id}", response_model=TryOnJobStatusResponse)
def get_job_status(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return get_tryon_job_for_user(db, job_id, current_user["id"])


@router.post("/jobs/{job_id}/cancel", response_model=TryOnJobStatusResponse)
def cancel_job(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return cancel_tryon_job_for_user(db, job_id, current_user["id"])


@router.get("/result/{job_id}")
def get_tryon_result_image(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
):
    return _serve_tryon_result(db, job_id, current_user["id"])


@router.get("/history", response_model=List[TryOnHistoryItemResponse])
def get_history(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    return get_user_tryon_history(db, current_user["id"])


@router.delete("/history/{history_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history(
    history_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> None:
    delete_user_tryon_history_item(db, history_id, current_user["id"])
