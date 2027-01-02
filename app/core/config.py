"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings resolved relative to the backend root directory."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AI Clothing Marketplace"
    APP_ENV: str = "development"

    MONGODB_URL: str = "mongodb://localhost:27017"
    DATABASE_NAME: str = "clothing_website"

    JWT_SECRET_KEY: str = "replace_with_secure_secret"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    ADMIN_EMAIL: str = "upkaklotar7@gmail.com"
    ADMIN_INITIAL_PASSWORD: Optional[str] = None

    BREVO_API_KEY: Optional[str] = None
    BREVO_SENDER_EMAIL: Optional[str] = None
    BREVO_SENDER_NAME: str = "AI Clothing Marketplace"
    OTP_EXPIRY_MINUTES: int = 5

    MODEL_WEIGHTS_PATH: str = "fashn-vton-1.5/weights"
    BEST_MODEL_PATH: str = "fashn-vton-1.5/best.pt"
    MODEL_DEVICE: str = "cpu"

    AI_PROVIDER: str = "modal"
    MODAL_TRYON_URL: Optional[str] = None
    MODAL_API_TOKEN: Optional[str] = None
    MODAL_MONTHLY_BUDGET_USD: float = 25.0
    MODAL_MAX_OUT_OF_POCKET_USD: float = 0.0
    MODAL_T4_USD_PER_SECOND: float = 0.00018
    MODAL_ESTIMATED_COLD_OVERHEAD_USD: float = 0.015
    HF_TOKEN: Optional[str] = None
    HF_SPACE_ID: str = "fashn-ai/fashn-vton-1.5"

    DEFAULT_INFERENCE_STEPS: int = 20
    QUALITY_INFERENCE_STEPS: int = 30
    MAX_IMAGE_SIZE: int = 1024
    MAX_UPLOAD_SIZE_MB: int = 10
    MAX_CONCURRENT_INFERENCE: int = 1
    INFERENCE_TIMEOUT_SECONDS: int = 600
    MIN_REQUIRED_FREE_RAM_GB: float = 1.2
    TRYON_RATE_LIMIT_REQUESTS: int = 5
    TRYON_RATE_LIMIT_WINDOW_SECONDS: int = 3600
    TEMP_IMAGE_RETENTION_HOURS: int = 24

    FRONTEND_URL: str = "http://localhost:5173"

    CLOUDINARY_CLOUD_NAME: Optional[str] = None
    CLOUDINARY_API_KEY: Optional[str] = None
    CLOUDINARY_API_SECRET: Optional[str] = None

    @property
    def backend_dir(self) -> Path:
        return BACKEND_DIR

    @property
    def resolved_model_weights_path(self) -> Path:
        """Resolve MODEL_WEIGHTS_PATH relative to backend_dir with fallback detection."""
        raw = Path(self.MODEL_WEIGHTS_PATH)
        candidate = raw if raw.is_absolute() else (BACKEND_DIR / raw)
        if candidate.exists() and (candidate / "model.safetensors").exists():
            return candidate.resolve()

        fallbacks = [
            BACKEND_DIR / "weights",
            BACKEND_DIR / "FASHN_VTON_1_5_Model" / "weights",
        ]
        for fb in fallbacks:
            if fb.exists() and (fb / "model.safetensors").exists():
                return fb.resolve()

        return candidate.resolve()

    @property
    def resolved_fashn_package_dir(self) -> Path:
        """Resolve the local fashn-vton-1.5 source directory."""
        candidates = [
            BACKEND_DIR / "fashn-vton-1.5",
            BACKEND_DIR / "FASHN_VTON_1_5_Model" / "fashn-vton-1.5",
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()
        return (BACKEND_DIR / "fashn-vton-1.5").resolve()

    @property
    def resolved_best_model_path(self) -> Path:
        """Resolve BEST_MODEL_PATH relative to backend_dir."""
        raw = Path(self.BEST_MODEL_PATH)
        candidate = raw if raw.is_absolute() else (BACKEND_DIR / raw)
        if candidate.is_file():
            return candidate.resolve()
        fallbacks = [
            BACKEND_DIR / "fashn-vton-1.5" / "best.pt",
            BACKEND_DIR / "best.pt",
        ]
        for fb in fallbacks:
            if fb.is_file():
                return fb.resolve()
        return candidate.resolve()

    @property
    def uploads_dir(self) -> Path:
        return BACKEND_DIR / "uploads"

    @property
    def logs_dir(self) -> Path:
        return BACKEND_DIR / "logs"

    @property
    def ai_provider(self) -> str:
        val = (self.AI_PROVIDER or "modal").strip().lower()
        if val == "local":
            return "local"
        return "modal"

    @property
    def cloudinary_enabled(self) -> bool:
        return bool(
            self.CLOUDINARY_CLOUD_NAME
            and self.CLOUDINARY_API_KEY
            and self.CLOUDINARY_API_SECRET
        )

    @property
    def brevo_enabled(self) -> bool:
        return bool(self.BREVO_API_KEY and self.BREVO_SENDER_EMAIL)


@lru_cache
def get_settings() -> Settings:
    return Settings()
