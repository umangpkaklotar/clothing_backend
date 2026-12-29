"""Local and optional Cloudinary image storage service with retention cleanup."""

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from typing import Optional
import uuid

from PIL import Image

from app.core.config import get_settings
from app.utils.image_utils import save_pil_image

logger = logging.getLogger("app.storage")


class StorageService:
    """Manages local upload storage, optional Cloudinary uploads, and temporary file cleanup."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.uploads_root = self.settings.uploads_dir
        self.products_dir = self.uploads_root / "products"
        self.persons_dir = self.uploads_root / "persons"
        self.results_dir = self.uploads_root / "results"
        self.ensure_directories()

        self._cloudinary_configured = False
        if self.settings.cloudinary_enabled:
            try:
                import cloudinary

                cloudinary.config(
                    cloud_name=self.settings.CLOUDINARY_CLOUD_NAME,
                    api_key=self.settings.CLOUDINARY_API_KEY,
                    api_secret=self.settings.CLOUDINARY_API_SECRET,
                    secure=True,
                )
                self._cloudinary_configured = True
                logger.info("Cloudinary storage integration enabled")
            except Exception as exc:
                logger.warning("Failed to configure Cloudinary: %s", exc)

    def ensure_directories(self) -> None:
        for directory in (self.products_dir, self.persons_dir, self.results_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def save_person_image(self, image: Image.Image, job_id: str) -> Path:
        filename = f"person_{job_id}_{uuid.uuid4().hex[:8]}.png"
        return save_pil_image(image, self.persons_dir / filename, fmt="PNG")

    def save_result_image(self, image: Image.Image, job_id: str) -> Path:
        filename = f"tryon_{job_id}_{uuid.uuid4().hex[:8]}.png"
        return save_pil_image(image, self.results_dir / filename, fmt="PNG")

    def save_product_image(self, image: Image.Image, prefix: str = "product") -> str:
        filename = f"{prefix}_{uuid.uuid4().hex[:12]}.png"
        dest = save_pil_image(image, self.products_dir / filename, fmt="PNG")
        if self._cloudinary_configured:
            uploaded_url = self._upload_to_cloudinary(dest, folder="clothing_website/products")
            if uploaded_url:
                return uploaded_url
        return f"/uploads/products/{filename}"

    def _upload_to_cloudinary(self, file_path: Path, folder: str) -> Optional[str]:
        try:
            import cloudinary.uploader

            res = cloudinary.uploader.upload(str(file_path), folder=folder, resource_type="image")
            return res.get("secure_url")
        except Exception as exc:
            logger.warning("Cloudinary upload failed for %s: %s", file_path, exc)
            return None

    def delete_file_safely(self, file_path: Optional[str]) -> bool:
        if not file_path:
            return False
        try:
            path = Path(file_path)
            if path.exists() and path.is_file():
                path.unlink()
                return True
        except Exception as exc:
            logger.warning("Could not delete file %s: %s", file_path, exc)
        return False

    def cleanup_expired_temp_files(self) -> int:
        """Delete transient person uploads older than configured retention hours."""
        retention_hours = self.settings.TEMP_IMAGE_RETENTION_HOURS
        if retention_hours <= 0:
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(hours=retention_hours)
        removed = 0
        if not self.persons_dir.exists():
            return 0
        for entry in self.persons_dir.iterdir():
            if entry.is_file():
                mtime = datetime.fromtimestamp(entry.stat().st_mtime, tz=timezone.utc)
                if mtime < cutoff:
                    if self.delete_file_safely(str(entry)):
                        removed += 1
        return removed


storage_service = StorageService()
