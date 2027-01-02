"""Virtual try-on orchestration service: job creation, async execution, Cloudinary & privacy retention."""

import asyncio
from collections import OrderedDict
from datetime import datetime, timezone
import inspect
import io
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from PIL import Image
from pymongo import DESCENDING
from pymongo.database import Database

from app.ai.image_processor import ImageProcessor
from app.ai.modal_tryon import ModalTryOnError
from app.ai.model_loader import TryOnCancelledError, model_manager
from app.ai.virtual_tryon import virtual_tryon_engine
from app.core.config import BACKEND_DIR, get_settings
from app.core.database import db_manager
from app.core.security import rate_limiter
from app.models.tryon_history import new_tryon_history_document, new_tryon_job_document
from app.services.cloudinary_service import cloudinary_service
from app.services.job_service import tryon_job_queue
from app.services.product_service import get_product_by_id
from app.services.storage_service import storage_service
from app.utils.image_utils import open_validated_image, resize_aspect_preserve
from app.utils.validators import resolve_garment_photo_type, resolve_vton_category

logger = logging.getLogger("app.services.tryon")

_EPHEMERAL_LOCK = threading.Lock()
_EPHEMERAL_RESULTS: "OrderedDict[str, Tuple[float, bytes]]" = OrderedDict()
_EPHEMERAL_MAX_ITEMS = 32
_EPHEMERAL_TTL_SECONDS = 1800.0


def _store_ephemeral_png(job_id: str, png_bytes: bytes) -> None:
    now = time.monotonic()
    with _EPHEMERAL_LOCK:
        expired = [k for k, (ts, _) in _EPHEMERAL_RESULTS.items() if now - ts > _EPHEMERAL_TTL_SECONDS]
        for k in expired:
            _EPHEMERAL_RESULTS.pop(k, None)
        _EPHEMERAL_RESULTS[job_id] = (now, png_bytes)
        _EPHEMERAL_RESULTS.move_to_end(job_id)
        while len(_EPHEMERAL_RESULTS) > _EPHEMERAL_MAX_ITEMS:
            _EPHEMERAL_RESULTS.popitem(last=False)


def get_ephemeral_png(job_id: str) -> Optional[bytes]:
    now = time.monotonic()
    with _EPHEMERAL_LOCK:
        entry = _EPHEMERAL_RESULTS.get(job_id)
        if not entry:
            return None
        ts, payload = entry
        if now - ts > _EPHEMERAL_TTL_SECONDS:
            _EPHEMERAL_RESULTS.pop(job_id, None)
            return None
        return payload


def _current_month_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def get_monthly_modal_usage(db: Database) -> Dict[str, Any]:
    """Return current UTC month's Modal estimated usage against the $25 Starter credit budget."""
    settings = get_settings()
    month_key = _current_month_key()
    budget_usd = round(max(0.0, float(settings.MODAL_MONTHLY_BUDGET_USD)), 2)
    doc = db["ai_usage_monthly"].find_one({"month": month_key})
    spend_usd = round(float(doc.get("estimated_spend_usd") or 0.0), 4) if doc else 0.0
    request_count = int(doc.get("request_count") or 0) if doc else 0
    quota_exhausted = bool(doc.get("quota_exhausted", False)) if doc else False
    if spend_usd >= budget_usd and budget_usd > 0:
        quota_exhausted = True
    return {
        "month": month_key,
        "monthly_budget_usd": budget_usd,
        "estimated_spend_usd": spend_usd,
        "remaining_budget_usd": round(max(0.0, budget_usd - spend_usd), 4),
        "request_count": request_count,
        "quota_exhausted": quota_exhausted,
    }


def _enforce_monthly_modal_budget(db: Database) -> None:
    settings = get_settings()
    if settings.ai_provider != "modal":
        return
    usage = get_monthly_modal_usage(db)
    if usage["quota_exhausted"]:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Monthly AI quota exhausted",
        )


def _record_modal_usage(gpu_duration_seconds: Optional[float]) -> None:
    settings = get_settings()
    if settings.ai_provider != "modal" or not db_manager.connected or db_manager.db is None:
        return
    month_key = _current_month_key()
    dur = max(1.0, float(gpu_duration_seconds or 30.0))
    est_cost = round(
        float(settings.MODAL_ESTIMATED_COLD_OVERHEAD_USD) + dur * float(settings.MODAL_T4_USD_PER_SECOND),
        6,
    )
    now = datetime.now(timezone.utc)
    updated = db_manager.db["ai_usage_monthly"].find_one_and_update(
        {"month": month_key},
        {
            "$inc": {"estimated_spend_usd": est_cost, "request_count": 1, "total_gpu_seconds": round(dur, 2)},
            "$set": {"updated_at": now},
            "$setOnInsert": {"month": month_key, "quota_exhausted": False, "created_at": now},
        },
        upsert=True,
        return_document=True,
    )
    if updated and float(updated.get("estimated_spend_usd") or 0.0) >= float(settings.MODAL_MONTHLY_BUDGET_USD):
        db_manager.db["ai_usage_monthly"].update_one(
            {"month": month_key},
            {"$set": {"quota_exhausted": True, "updated_at": now}},
        )


def _mark_modal_quota_exhausted() -> None:
    settings = get_settings()
    if not db_manager.connected or db_manager.db is None:
        return
    month_key = _current_month_key()
    now = datetime.now(timezone.utc)
    db_manager.db["ai_usage_monthly"].update_one(
        {"month": month_key},
        {
            "$set": {
                "quota_exhausted": True,
                "estimated_spend_usd": float(settings.MODAL_MONTHLY_BUDGET_USD),
                "updated_at": now,
            },
            "$setOnInsert": {"month": month_key, "request_count": 0, "total_gpu_seconds": 0.0, "created_at": now},
        },
        upsert=True,
    )


def _enforce_tryon_rate_limit(user_id: str, client_ip: str = "") -> None:
    settings = get_settings()
    rate_limiter.check(
        f"tryon:user:{user_id}",
        max_requests=max(1, int(settings.TRYON_RATE_LIMIT_REQUESTS)),
        window_seconds=max(60, int(settings.TRYON_RATE_LIMIT_WINDOW_SECONDS)),
    )
    if client_ip:
        rate_limiter.check(
            f"tryon:ip:{client_ip}",
            max_requests=max(2, int(settings.TRYON_RATE_LIMIT_REQUESTS) * 2),
            window_seconds=max(60, int(settings.TRYON_RATE_LIMIT_WINDOW_SECONDS)),
        )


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
    client_ip: str = "",
) -> Dict[str, Any]:
    """Validate inputs, enforce monthly budget & per-user rate limit, and queue job."""
    settings = get_settings()
    _enforce_monthly_modal_budget(db)
    _enforce_tryon_rate_limit(user["id"], client_ip=client_ip)

    if len(person_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded person image exceeds the 10 MB limit.",
        )

    if not model_manager.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=model_manager.availability_message,
        )

    existing_active = db["tryon_jobs"].find_one(
        {"user_id": user["id"], "status": {"$in": ["Queued", "Processing", "Generating outfit"]}},
        {"job_id": 1, "_id": 0},
    )
    if existing_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Try-on job {existing_active['job_id']} is already running. "
                "Please wait for completion or cancel it before starting another generation."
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
        max_upload_size_mb=min(10, settings.MAX_UPLOAD_SIZE_MB),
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

    # Never save user photos to disk unless user explicitly opts into temporary retention
    person_path_str = ""
    person_mem_bytes: Optional[bytes] = None
    if retain_person_image:
        person_path = storage_service.save_person_image(validation.image, job_doc["job_id"])
        person_path_str = str(person_path)
        job_doc["person_image_path"] = person_path_str
    else:
        mem_buf = io.BytesIO()
        validation.image.convert("RGB").save(mem_buf, format="PNG")
        person_mem_bytes = mem_buf.getvalue()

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
                "person_image_path": person_path_str,
                "person_bytes_mem": person_mem_bytes,
                "garment_image_ref": garment_ref,
                "mode": normalized_mode,
                "num_timesteps": steps,
                "seed": seed,
                "guidance_scale": 1.5,
                "save_to_history": bool(save_to_history),
                "retain_person_image": bool(retain_person_image),
                "ephemeral_only": not bool(save_to_history),
                "initial_warnings": validation.warnings,
            }
        )
    except Exception:
        if person_path_str:
            storage_service.delete_file_safely(person_path_str)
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


async def create_and_enqueue_direct_tryon_job(
    db: Database,
    *,
    user: Dict[str, Any],
    person_bytes: bytes,
    garment_bytes: bytes,
    category: str = "auto",
    photo_type: str = "flat-lay",
    num_timesteps: int = 20,
    seed: int = 42,
    client_ip: str = "",
) -> Dict[str, Any]:
    """
    Validate direct two-image try-on request (`POST /try-on`), keep all user photos strictly
    in memory (never saved to disk), enforce 10 MB cap + per-user rate limit, and queue job.
    """
    settings = get_settings()
    _enforce_monthly_modal_budget(db)
    _enforce_tryon_rate_limit(user["id"], client_ip=client_ip)

    max_bytes = 10 * 1024 * 1024
    if len(person_bytes) > max_bytes or len(garment_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Each uploaded image must be 10 MB or smaller.",
        )

    if not model_manager.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=model_manager.availability_message,
        )

    existing_active = db["tryon_jobs"].find_one(
        {"user_id": user["id"], "status": {"$in": ["Queued", "Processing", "Generating outfit"]}},
        {"job_id": 1, "_id": 0},
    )
    if existing_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Try-on job {existing_active['job_id']} is already running. "
                "Please wait for completion or cancel it before starting another generation."
            ),
        )

    norm_cat = (category or "auto").strip().lower()
    if norm_cat not in {"tops", "bottoms", "one-pieces", "auto"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="category must be one of: tops, bottoms, one-pieces, auto.",
        )
    norm_photo_type = resolve_garment_photo_type((photo_type or "flat-lay").strip().lower())

    processor = ImageProcessor(max_image_size=settings.MAX_IMAGE_SIZE, max_upload_size_mb=10)
    try:
        person_val = processor.process_upload(person_bytes, check_single_person=True)
        garment_val = processor.process_upload(garment_bytes, check_single_person=False)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    p_buf = io.BytesIO()
    g_buf = io.BytesIO()
    person_val.image.convert("RGB").save(p_buf, format="PNG")
    garment_val.image.convert("RGB").save(g_buf, format="PNG")

    steps = max(10, min(int(num_timesteps), 50))
    job_doc = new_tryon_job_document(
        user_id=user["id"],
        product_id="direct-upload",
        product_name="Custom Uploaded Garment",
        vton_category=norm_cat,
        garment_photo_type=norm_photo_type,
        person_image_path="",
        garment_image_path="",
        mode="quality" if steps >= 25 else "fast",
        num_timesteps=steps,
        seed=seed,
        guidance_scale=1.5,
        save_to_history=False,
        retain_person_image=False,
    )
    job_doc["warnings"] = person_val.warnings
    db["tryon_jobs"].insert_one(job_doc)

    await tryon_job_queue.enqueue(
        {
            "job_id": job_doc["job_id"],
            "user_id": user["id"],
            "product_id": "direct-upload",
            "product_name": "Custom Uploaded Garment",
            "vton_category": norm_cat,
            "garment_photo_type": norm_photo_type,
            "person_image_path": "",
            "person_bytes_mem": p_buf.getvalue(),
            "garment_bytes_mem": g_buf.getvalue(),
            "garment_image_ref": "",
            "mode": job_doc["mode"],
            "num_timesteps": steps,
            "seed": seed,
            "guidance_scale": 1.5,
            "save_to_history": False,
            "retain_person_image": False,
            "ephemeral_only": True,
            "result_url_prefix": "/try-on/result",
            "initial_warnings": person_val.warnings,
        }
    )

    return {
        "job_id": job_doc["job_id"],
        "status": job_doc["status"],
        "stage_message": job_doc["stage_message"],
        "product_id": "direct-upload",
        "vton_category": norm_cat,
        "garment_photo_type": norm_photo_type,
        "mode": job_doc["mode"],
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
    started_at = datetime.now(timezone.utc)
    heartbeat_stop = asyncio.Event()

    def _compute_elapsed() -> float:
        return round(max(0.0, (datetime.now(timezone.utc) - started_at).total_seconds()), 1)

    def report_progress(
        message: str,
        progress_pct: Optional[int] = None,
        current_step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        update_data: Dict[str, Any] = {
            "status": "Generating outfit",
            "stage_message": message,
            "last_heartbeat_at": now,
            "elapsed_seconds": _compute_elapsed(),
        }
        update_data["progress_percent"] = (
            max(0, min(99, int(progress_pct))) if progress_pct is not None else None
        )
        if current_step is not None:
            update_data["current_step"] = int(current_step)
        if total_steps is not None:
            update_data["total_steps"] = int(total_steps)
        _update_job_status(job_id, update_data)

    async def _heartbeat_loop() -> None:
        while not heartbeat_stop.is_set():
            try:
                await asyncio.wait_for(heartbeat_stop.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                _update_job_status(
                    job_id,
                    {
                        "last_heartbeat_at": datetime.now(timezone.utc),
                        "elapsed_seconds": _compute_elapsed(),
                    },
                )

    heartbeat_task = asyncio.create_task(_heartbeat_loop(), name=f"tryon-hb-{job_id[:8]}")

    try:
        _update_job_status(
            job_id,
            {
                "status": "Processing",
                "stage_message": "Preparing person & garment images",
                "progress_percent": None,
                "current_step": 0,
                "total_steps": int(job_payload["num_timesteps"]),
                "started_at": started_at,
                "last_heartbeat_at": started_at,
                "elapsed_seconds": 0.0,
            },
        )

        person_mem = job_payload.get("person_bytes_mem")
        if person_mem:
            person_img, _ = open_validated_image(person_mem)
        else:
            person_bytes = Path(person_path).read_bytes()
            person_img, _ = open_validated_image(person_bytes)
        person_img = resize_aspect_preserve(person_img, max_dim=settings.MAX_IMAGE_SIZE)

        garment_mem = job_payload.get("garment_bytes_mem")
        if garment_mem:
            garment_img, _ = open_validated_image(garment_mem)
            garment_img = resize_aspect_preserve(garment_img, max_dim=settings.MAX_IMAGE_SIZE)
        else:
            garment_img = _load_product_garment_image(
                job_payload["garment_image_ref"],
                max_dim=settings.MAX_IMAGE_SIZE,
            )

        _update_job_status(
            job_id,
            {
                "status": "Generating outfit",
                "stage_message": f"Running FASHN VTON v1.5 ({job_payload['num_timesteps']} steps)",
                "progress_percent": None,
                "last_heartbeat_at": datetime.now(timezone.utc),
                "elapsed_seconds": _compute_elapsed(),
            },
        )

        sig_params = inspect.signature(virtual_tryon_engine.run_inference).parameters
        run_kwargs: Dict[str, Any] = {
            "person_image": person_img,
            "garment_image": garment_img,
            "category": job_payload["vton_category"],
            "garment_photo_type": job_payload["garment_photo_type"],
            "num_timesteps": job_payload["num_timesteps"],
            "guidance_scale": job_payload["guidance_scale"],
            "seed": job_payload["seed"],
        }
        if "progress_callback" in sig_params:
            run_kwargs["progress_callback"] = report_progress
        if "cancel_check" in sig_params:
            run_kwargs["cancel_check"] = lambda: tryon_job_queue.is_cancelled(job_id)

        output = await asyncio.to_thread(virtual_tryon_engine.run_inference, **run_kwargs)

        if tryon_job_queue.is_cancelled(job_id):
            raise TryOnCancelledError("Try-on generation cancelled by user.")

        url_prefix = job_payload.get("result_url_prefix", "/api/tryon/result")
        result_url = f"{url_prefix}/{job_id}"
        result_path_str = ""
        cloud_asset: Dict[str, str] = {}

        if job_payload.get("ephemeral_only", False):
            # Do not save images to disk for ephemeral/direct /try-on runs
            out_buf = io.BytesIO()
            output.final_image.convert("RGB").save(out_buf, format="PNG")
            _store_ephemeral_png(job_id, out_buf.getvalue())
        else:
            result_path = storage_service.save_result_image(output.final_image, job_id)
            result_path_str = str(result_path)
            if job_payload.get("save_to_history") and cloudinary_service.enabled:
                try:
                    cloud_asset = cloudinary_service.upload_pil_image(
                        output.final_image,
                        folder=cloudinary_service.user_tryon_folder(job_payload["user_id"]),
                        public_name=f"tryon_{job_id}",
                    )
                except Exception as exc:
                    logger.warning("Cloudinary try-on history upload failed for %s: %s", job_id, exc)

        if settings.ai_provider == "modal":
            _record_modal_usage(
                (output.preservation_metrics or {}).get("gpu_duration_seconds") or output.duration_seconds
            )

        combined_warnings: List[str] = list(dict.fromkeys(job_payload.get("initial_warnings", []) + output.warnings))
        now = datetime.now(timezone.utc)
        _update_job_status(
            job_id,
            {
                "status": "Completed",
                "stage_message": "Virtual try-on complete",
                "progress_percent": 100,
                "current_step": int(job_payload["num_timesteps"]),
                "total_steps": int(job_payload["num_timesteps"]),
                "last_heartbeat_at": now,
                "elapsed_seconds": _compute_elapsed(),
                "result_image_path": result_path_str,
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
                result_image_path=result_path_str,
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
    except TryOnCancelledError:
        logger.info("Try-on job %s cancelled cleanly by user", job_id)
        now = datetime.now(timezone.utc)
        _update_job_status(
            job_id,
            {
                "status": "Cancelled",
                "stage_message": "Generation cancelled by user",
                "cancelled": True,
                "last_heartbeat_at": now,
                "elapsed_seconds": _compute_elapsed(),
                "error": None,
                "error_code": None,
                "completed_at": now,
            },
        )
    except ModalTryOnError as exc:
        logger.warning("Modal GPU try-on job %s failed [%s]: %s", job_id, exc.code, exc)
        if exc.code == "quota_exhausted":
            _mark_modal_quota_exhausted()
        now = datetime.now(timezone.utc)
        _update_job_status(
            job_id,
            {
                "status": "Failed",
                "stage_message": "Monthly AI quota exhausted" if exc.code == "quota_exhausted" else "Modal GPU inference failed",
                "progress_percent": None,
                "last_heartbeat_at": now,
                "elapsed_seconds": _compute_elapsed(),
                "error": "Monthly AI quota exhausted" if exc.code == "quota_exhausted" else str(exc),
                "error_code": exc.code,
                "completed_at": now,
            },
        )
    except MemoryError as exc:
        logger.error("Try-on job %s hit memory limit: %s", job_id, exc)
        now = datetime.now(timezone.utc)
        _update_job_status(
            job_id,
            {
                "status": "Failed",
                "stage_message": "Insufficient CPU/RAM memory",
                "progress_percent": None,
                "last_heartbeat_at": now,
                "elapsed_seconds": _compute_elapsed(),
                "error": str(exc),
                "error_code": "memory_error",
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
                "progress_percent": None,
                "last_heartbeat_at": now,
                "elapsed_seconds": _compute_elapsed(),
                "error": str(exc),
                "error_code": "inference_error",
                "completed_at": now,
            },
        )
    finally:
        heartbeat_stop.set()
        try:
            await heartbeat_task
        except Exception:
            pass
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
    if job.get("status") in ("Queued", "Processing", "Generating outfit"):
        anchor = job.get("started_at") or job.get("created_at")
        if anchor is not None:
            if getattr(anchor, "tzinfo", None) is None:
                anchor = anchor.replace(tzinfo=timezone.utc)
            job["elapsed_seconds"] = round(max(0.0, (datetime.now(timezone.utc) - anchor).total_seconds()), 1)
    return job


def cancel_tryon_job_for_user(db: Database, job_id: str, user_id: str) -> Dict[str, Any]:
    job = get_tryon_job_for_user(db, job_id, user_id)
    current_status = job.get("status")
    if current_status in ("Completed", "Failed", "Cancelled"):
        return job

    tryon_job_queue.request_cancel(job_id)
    now = datetime.now(timezone.utc)
    if current_status == "Queued":
        db["tryon_jobs"].update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "Cancelled",
                    "stage_message": "Generation cancelled before start",
                    "cancelled": True,
                    "updated_at": now,
                    "completed_at": now,
                }
            },
        )
    else:
        db["tryon_jobs"].update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "stage_message": "Cancelling after current CPU diffusion step...",
                    "cancelled": True,
                    "updated_at": now,
                }
            },
        )
    return get_tryon_job_for_user(db, job_id, user_id)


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
