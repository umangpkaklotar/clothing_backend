"""MongoDB document builders for tryon_jobs and tryon_history."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid


def new_tryon_job_document(
    user_id: str,
    product_id: str,
    product_name: str,
    vton_category: str,
    garment_photo_type: str,
    person_image_path: str,
    garment_image_path: str,
    mode: str,
    num_timesteps: int,
    seed: int,
    guidance_scale: float,
    save_to_history: bool,
    retain_person_image: bool,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "job_id": str(uuid.uuid4()),
        "user_id": user_id,
        "product_id": product_id,
        "product_name": product_name,
        "vton_category": vton_category,
        "garment_photo_type": garment_photo_type,
        "status": "Queued",
        "stage_message": "Queued for local CPU pipeline",
        "progress_percent": None,
        "current_step": 0,
        "total_steps": num_timesteps,
        "cancelled": False,
        "started_at": None,
        "last_heartbeat_at": now,
        "elapsed_seconds": 0.0,
        "person_image_path": person_image_path,
        "garment_image_path": garment_image_path,
        "result_image_path": None,
        "result_url": None,
        "mode": mode,
        "num_timesteps": num_timesteps,
        "seed": seed,
        "guidance_scale": guidance_scale,
        "save_to_history": save_to_history,
        "retain_person_image": retain_person_image,
        "warnings": [],
        "preservation_metrics": None,
        "error": None,
        "error_code": None,
        "duration_seconds": None,
        "created_at": now,
        "updated_at": now,
        "completed_at": None,
    }


def new_tryon_history_document(
    user_id: str,
    job_id: str,
    product_id: str,
    product_name: str,
    vton_category: str,
    result_image_path: str,
    result_url: str,
    seed: int,
    mode: str,
    warnings: Optional[List[str]] = None,
    preservation_metrics: Optional[Dict[str, Any]] = None,
    person_image_retained: bool = False,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "id": str(uuid.uuid4()),
        "user_id": user_id,
        "job_id": job_id,
        "product_id": product_id,
        "product_name": product_name,
        "vton_category": vton_category,
        "result_image_path": result_image_path,
        "result_url": result_url,
        "seed": seed,
        "mode": mode,
        "warnings": warnings or [],
        "preservation_metrics": preservation_metrics or {},
        "person_image_retained": person_image_retained,
        "created_at": now,
    }
