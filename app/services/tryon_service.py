"""Virtual try-on orchestration service: job creation, async execution, Cloudinary & privacy retention."""

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Dict, List

from fastapi import HTTPException, status
from PIL import Image
from pymongo import DESCENDING
from pymongo.database import Database

from app.ai.image_processor import ImageProcessor
from app.ai.model_loader import model_manager
from app.ai.remote_tryon import RemoteTryOnError
from app.ai.virtual_tryon import virtual_tryon_engine
from app.core.config import BACKEND_DIR, get_settings
from app.core.database import db_manager
from app.models.tryon_history import new_tryon_history_document, new_tryon_job_document
from app.services.cloudinary_service import cloudinary_service
from app.services.job_service import tryon_job_queue
from app.services.product_service import get_product_by_id
from app.services.storage_service import storage_service
from app.utils.image_utils import open_validated_image, resize_aspect_preserve
from app.utils.validators import resolve_garment_photo_type, resolve_vton_category

logger = logging.getLogger("app.services.tryon")


def _load_product_garment_image(garment_image_ref: str, max_dim: int = 1024) -> Image.Image:
    """Resolve a product garment image from Cloudinary/HTTPS URL or local uploads."""
    ref = garment_image_ref.strip()
    if ref.startswith("/uploads/"):
        rel = ref.lstrip("/")
        local_path = BACKEND_DIR / rel
        if local_path.is_file():
            img, _ = open_validated_image(local_path.read_bytes())
            return resize_aspect_preserve(img, max_dim=max_dim)
    elif ref.startswith("/static/"):
        rel = ref.lstrip("/")
        local_path = BACKEND_DIR / "app" / rel
        if local_path.is_file():
            img, _ = open_validated_image(local_path.read_bytes())
            return resize_aspect_preserve(img, max_dim=max_dim)
    elif ref.startswith("http://") or ref.startswith("https://"):
        import httpx

        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            resp = client.get(ref)
            resp.raise_for_status()
            img, _ = open_validated_image(resp.content)
            return resize_aspect_preserve(img, max_dim=max_dim)
    else:
        local_path = Path(ref)
        if not local_path.is_absolute():
            local_path = BACKEND_DIR / ref
        if local_path.is_file():
            img, _ = open_validated_image(local_path.read_bytes())
            return resize_aspect_preserve(img, max_dim=max_dim)

    raise FileNotFoundError(f"Garment image could not be loaded from '{garment_image_ref}'.")


async def create_and_enqueue_tryon_job(
    db: Database,
    *,
    user: Dict[str, Any],
    product_id: str,
    person_bytes: bytes,
    mode: str = "fast",
    seed: int = 42,
    save_to_history: bool = False,
    retain_person_image: bool = False,
    remote_consent: bool = False,
) -> Dict[str, Any]:
    """Validate inputs, check provider readiness & consent, persist temp upload, and queue job."""
    settings = get_settings()

    if not model_manager.loaded or (model_manager.provider == "local" and model_manager.pipeline is None):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=model_manager.availability_message,
        )

    if model_manager.provider == "huggingface" and not remote_consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Explicit user consent is required before sending your uploaded photo and garment image "
                "to the remote Hugging Face ZeroGPU Space."
            ),
        )

    product = get_product_by_id(db, product_id)
    if not product.get("tryon_enabled", True):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Virtual try-on is disabled for this product.",
        )

    vton_category = resolve_vton_category(product.get("category"), product.get("vton_category"))
    garment_photo_type = resolve_garment_photo_type(product.get("garment_photo_type"))
    garment_ref = (product.get("tryon_image") or {}).get("image_url") or product.get("garment_image", "")

    processor = ImageProcessor(
        max_image_size=settings.MAX_IMAGE_SIZE,
        max_upload_size_mb=settings.MAX_UPLOAD_SIZE_MB,
    )
    pose_detector = getattr(model_manager.pipeline, "pose_model", None) if model_manager.pipeline is not None else None
    try:
        validation = processor.process_upload(
            person_bytes,
            check_single_person=True,
            pose_detector=pose_detector,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    steps = settings.QUALITY_INFERENCE_STEPS if mode == "quality" else settings.DEFAULT_INFERENCE_STEPS
    normalized_mode = "quality" if mode == "quality" else "fast"

    job_doc = new_tryon_job_document(
        user_id=user["id"],
        product_id=product["id"],
        product_name=product["name"],
        vton_category=vton_category,
        garment_photo_type=garment_photo_type,
        person_image_path="",
        garment_image_path=garment_ref,
        mode=normalized_mode,
        num_timesteps=steps,
        seed=seed,
        guidance_scale=1.5,
        save_to_history=bool(save_to_history),
        retain_person_image=bool(retain_person_image),
    )
    job_doc["warnings"] = validation.warnings

    person_path = storage_service.save_person_image(validation.image, job_doc["job_id"])
    job_doc["person_image_path"] = str(person_path)

    try:
        db["tryon_jobs"].insert_one(job_doc)

        await tryon_job_queue.enqueue(
            {
                "job_id": job_doc["job_id"],
                "user_id": user["id"],
                "product_id": product["id"],
                "product_name": product["name"],
                "vton_category": vton_category,
                "garment_photo_type": garment_photo_type,
                "person_image_path": str(person_path),
                "garment_image_ref": garment_ref,
                "mode": normalized_mode,
                "num_timesteps": steps,
                "seed": seed,
                "guidance_scale": 1.5,
                "save_to_history": bool(save_to_history),
                "retain_person_image": bool(retain_person_image),
                "initial_warnings": validation.warnings,
            }
        )
    except Exception:
        storage_service.delete_file_safely(str(person_path))
        raise

    return {
        "job_id": job_doc["job_id"],
        "status": job_doc["status"],
        "stage_message": job_doc["stage_message"],
        "product_id": job_doc["product_id"],
        "vton_category": vton_category,
        "garment_photo_type": garment_photo_type,
        "mode": normalized_mode,
        "num_timesteps": steps,
        "seed": seed,
    }


def _update_job_status(job_id: str, updates: Dict[str, Any]) -> None:
    if db_manager.connected and db_manager.db is not None:
        updates["updated_at"] = datetime.now(timezone.utc)
        db_manager.db["tryon_jobs"].update_one({"job_id": job_id}, {"$set": updates})


async def process_tryon_job(job_payload: Dict[str, Any]) -> None:
    """Worker coroutine executed sequentially by TryOnJobQueue."""
    job_id = job_payload["job_id"]
    settings = get_settings()
    person_path = job_payload["person_image_path"]

    def report_progress(message: str, progress_pct: int | None = None) -> None:
        update_data: Dict[str, Any] = {"status": "Generating outfit", "stage_message": message}
        if progress_pct is not None:
            update_data["progress_percent"] = max(0, min(99, int(progress_pct)))
        _update_job_status(job_id, update_data)

    try:
        _update_job_status(
            job_id,
            {
                "status": "Processing",
                "stage_message": "Preparing person & garment images",
                "progress_percent": 10,
            },
        )

        person_bytes = Path(person_path).read_bytes()
        person_img, _ = open_validated_image(person_bytes)
        person_img = resize_aspect_preserve(person_img, max_dim=settings.MAX_IMAGE_SIZE)

        garment_img = _load_product_garment_image(
            job_payload["garment_image_ref"],
            max_dim=settings.MAX_IMAGE_SIZE,
        )

        _update_job_status(
            job_id,
            {
                "status": "Generating outfit",
                "stage_message": f"Starting FASHN VTON v1.5 ({job_payload['num_timesteps']} steps)",
                "progress_percent": 15,
            },
        )

        # Compatibility check: preserve existing monkeypatched signatures in tests that omit progress_callback
        import inspect

        if "progress_callback" in inspect.signature(virtual_tryon_engine.run_inference).parameters:
            output = await asyncio.to_thread(
                virtual_tryon_engine.run_inference,
                person_image=person_img,
                garment_image=garment_img,
                category=job_payload["vton_category"],
                garment_photo_type=job_payload["garment_photo_type"],
                num_timesteps=job_payload["num_timesteps"],
                guidance_scale=job_payload["guidance_scale"],
                seed=job_payload["seed"],
                progress_callback=report_progress,
            )
        else:
            output = await asyncio.to_thread(
                virtual_tryon_engine.run_inference,
                person_image=person_img,
                garment_image=garment_img,
                category=job_payload["vton_category"],
                garment_photo_type=job_payload["garment_photo_type"],
                num_timesteps=job_payload["num_timesteps"],
                guidance_scale=job_payload["guidance_scale"],
                seed=job_payload["seed"],
            )

        result_path = storage_service.save_result_image(output.final_image, job_id)
        result_url = f"/api/tryon/result/{job_id}"
        cloud_asset: Dict[str, str] = {}

        if job_payload.get("save_to_history") and cloudinary_service.enabled:
            try:
                cloud_asset = cloudinary_service.upload_pil_image(
                    output.final_image,
                    folder=cloudinary_service.user_tryon_folder(job_payload["user_id"]),
                    public_name=f"tryon_{job_id}",
                )
            except Exception as exc:
                logger.warning("Cloudinary try-on history upload failed for %s: %s", job_id, exc)

        combined_warnings: List[str] = list(dict.fromkeys(job_payload.get("initial_warnings", []) + output.warnings))
        now = datetime.now(timezone.utc)
        _update_job_status(
            job_id,
            {
                "status": "Completed",
                "stage_message": "Virtual try-on complete",
                "progress_percent": 100,
                "result_image_path": str(result_path),
                "result_cloud_url": cloud_asset.get("image_url"),
                "result_public_id": cloud_asset.get("public_id"),
                "result_url": result_url,
                "warnings": combined_warnings,
                "preservation_metrics": output.preservation_metrics,
                "duration_seconds": output.duration_seconds,
                "error": None,
                "error_code": None,
                "completed_at": now,
            },
        )

        if job_payload.get("save_to_history") and db_manager.connected and db_manager.db is not None:
            history_doc = new_tryon_history_document(
                user_id=job_payload["user_id"],
                job_id=job_id,
                product_id=job_payload["product_id"],
                product_name=job_payload["product_name"],
                vton_category=job_payload["vton_category"],
                result_image_path=str(result_path),
                result_url=result_url,
                seed=job_payload["seed"],
                mode=job_payload["mode"],
                warnings=combined_warnings,
                preservation_metrics=output.preservation_metrics,
                person_image_retained=bool(job_payload.get("retain_person_image")),
            )
            history_doc["result_cloud_url"] = cloud_asset.get("image_url")
            history_doc["result_public_id"] = cloud_asset.get("public_id")
            db_manager.db["tryon_history"].insert_one(history_doc)
    except RemoteTryOnError as exc:
        logger.warning("Remote try-on job %s failed [%s]: %s", job_id, exc.code, exc)
        now = datetime.now(timezone.utc)
        stage_by_code = {
            "quota_exhausted": "ZeroGPU quota exhausted",
            "queue_delay": "Remote GPU queue busy",
            "timeout": "Generation timed out",
            "auth_error": "Hugging Face authentication error",
            "space_unavailable": "Hugging Face Space unavailable",
            "network_error": "Remote connection error",
        }
        _update_job_status(
            job_id,
            {
                "status": "Failed",
                "stage_message": stage_by_code.get(exc.code, "Generation failed"),
                "progress_percent": 0,
                "error": str(exc),
                "error_code": exc.code,
                "completed_at": now,
            },
        )
    except Exception as exc:
        logger.exception("Try-on job %s failed: %s", job_id, exc)
        now = datetime.now(timezone.utc)
        _update_job_status(
            job_id,
            {
                "status": "Failed",
                "stage_message": "Generation failed",
                "progress_percent": 0,
                "error": str(exc),
                "error_code": "inference_error",
                "completed_at": now,
            },
        )
    finally:
        if not job_payload.get("retain_person_image", False):
            storage_service.delete_file_safely(person_path)
            _update_job_status(job_id, {"person_image_path": ""})
        storage_service.cleanup_expired_temp_files()


def get_tryon_job_for_user(db: Database, job_id: str, user_id: str) -> Dict[str, Any]:
    job = db["tryon_jobs"].find_one({"job_id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Try-on job not found.")
    if job["user_id"] != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this try-on job.")
    return job


def get_user_tryon_history(db: Database, user_id: str, limit: int = 30) -> List[Dict[str, Any]]:
    cursor = db["tryon_history"].find({"user_id": user_id}, {"_id": 0}).sort("created_at", DESCENDING).limit(limit)
    return list(cursor)


def delete_user_tryon_history_item(db: Database, history_id: str, user_id: str) -> None:
    item = db["tryon_history"].find_one({"id": history_id})
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="History record not found.")
    if item["user_id"] != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    storage_service.delete_file_safely(item.get("result_image_path"))
    if item.get("result_public_id"):
        cloudinary_service.delete_image(item["result_public_id"])

    if item.get("job_id"):
        job = db["tryon_jobs"].find_one({"job_id": item["job_id"]})
        if job and job.get("user_id") == user_id:
            storage_service.delete_file_safely(job.get("person_image_path"))
            storage_service.delete_file_safely(job.get("result_image_path"))
            if job.get("result_public_id"):
                cloudinary_service.delete_image(job["result_public_id"])

    db["tryon_history"].delete_one({"id": history_id, "user_id": user_id})
