"""Virtual Try-On job creation, status polling, authenticated result delivery, and history endpoints."""

from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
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
    create_and_enqueue_tryon_job,
    delete_user_tryon_history_item,
    get_tryon_job_for_user,
    get_user_tryon_history,
)

router = APIRouter(prefix="/api/tryon", tags=["Virtual Try-On"])


@router.post("/generate", response_model=TryOnGenerateResponse, status_code=status.HTTP_202_ACCEPTED)
async def generate_tryon(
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
    )


@router.get("/jobs/{job_id}", response_model=TryOnJobStatusResponse)
def get_job_status(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return get_tryon_job_for_user(db, job_id, current_user["id"])


@router.get("/result/{job_id}")
def get_tryon_result_image(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
):
    job = get_tryon_job_for_user(db, job_id, current_user["id"])
    if job.get("status") != "Completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Try-on result is not ready (status: {job.get('status')}).",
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
