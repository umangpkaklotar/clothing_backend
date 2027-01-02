"""FastAPI multi-vendor marketplace entrypoint with FASHN VTON v1.5 lifespan loading."""

from contextlib import asynccontextmanager
import logging
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.ai.model_loader import model_manager
from app.core.config import BACKEND_DIR, get_settings
from app.core.database import db_manager
from app.routes import admin, auth, bulk_upload, cart, orders, products, sellers, tryon, wishlist
from app.schemas.tryon import ModelStatusResponse
from app.services.audit_service import ensure_default_categories, ensure_initial_super_admin
from app.services.job_service import tryon_job_queue
from app.services.storage_service import storage_service
from app.services.tryon_service import process_tryon_job
from app.utils.logger import setup_app_logging

settings = get_settings()
setup_app_logging(settings.logs_dir)
logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup and shutdown lifecycle for DB bootstrap, AI provider, and job queue."""
    logger.info("Starting %s (%s)", settings.APP_NAME, settings.APP_ENV)
    storage_service.ensure_directories()
    removed = storage_service.cleanup_expired_temp_files()
    if removed:
        logger.info("Cleaned up %d expired temporary person images", removed)

    if db_manager.connect() and db_manager.db is not None:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        db_manager.db["tryon_jobs"].update_many(
            {"status": {"$in": ["Queued", "Processing", "Generating outfit"]}},
            {
                "$set": {
                    "status": "Failed",
                    "stage_message": "Interrupted by server restart",
                    "error": "Job was interrupted by a backend server restart.",
                    "updated_at": now,
                    "completed_at": now,
                }
            },
        )
        ensure_default_categories(db_manager.db)
        ensure_initial_super_admin(db_manager.db)

    model_manager.load_at_startup()

    tryon_job_queue.set_processor(process_tryon_job)
    await tryon_job_queue.start()

    yield

    logger.info("Shutting down %s", settings.APP_NAME)
    await tryon_job_queue.stop()
    model_manager.unload()
    db_manager.close()


app = FastAPI(
    title=settings.APP_NAME,
    description="Multi-Vendor AI Clothing Marketplace with FASHN VTON v1.5 Virtual Try-On",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


allowed_origins = list(dict.fromkeys([settings.FRONTEND_URL]))
if settings.APP_ENV.lower() == "development":
    for dev_origin in ("http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"):
        if dev_origin not in allowed_origins:
            allowed_origins.append(dev_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
)

storage_service.ensure_directories()
app.mount(
    "/uploads/products",
    StaticFiles(directory=str(storage_service.products_dir)),
    name="product-uploads",
)

static_dir = BACKEND_DIR / "app" / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount(
    "/static",
    StaticFiles(directory=str(static_dir)),
    name="static-assets",
)

# Register routers
app.include_router(auth.router)
app.include_router(sellers.router)
app.include_router(bulk_upload.router)
app.include_router(admin.router)
app.include_router(products.router)
app.include_router(tryon.router)
app.include_router(tryon.direct_router)
app.include_router(cart.router)
app.include_router(wishlist.router)
app.include_router(orders.router)


@app.get("/health", tags=["System"])
@app.get("/api/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "database_connected": db_manager.connected,
        "database_error": db_manager.last_error,
        "ai_provider": model_manager.provider,
        "model_loaded": model_manager.loaded,
        "cuda_available": model_manager.cuda_available,
    }


@app.get("/api/model/status", response_model=ModelStatusResponse, tags=["System"])
def model_status() -> Dict[str, Any]:
    return model_manager.get_status(
        queue_size=tryon_job_queue.queue_size,
        active_jobs=tryon_job_queue.active_jobs,
    )
