"""HTTPS client for calling the deployed Modal T4 GPU FASHN VTON v1.5 service."""

import io
import logging
from typing import Literal, Optional, Tuple

import httpx
from PIL import Image

from app.core.config import get_settings

logger = logging.getLogger("app.ai.modal_tryon")


class ModalTryOnError(RuntimeError):
    """Categorized user-safe error for remote Modal GPU inference failures."""

    def __init__(self, message: str, *, code: str = "modal_error") -> None:
        super().__init__(message)
        self.code = code


class ModalTryOnClient:
    """Calls the protected Modal T4 GPU `/try-on` endpoint without touching local disk."""

    def predict(
        self,
        *,
        person_image: Image.Image,
        garment_image: Image.Image,
        category: Literal["tops", "bottoms", "one-pieces", "auto"] = "auto",
        garment_photo_type: Literal["model", "flat-lay"] = "flat-lay",
        num_timesteps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 42,
    ) -> Tuple[Image.Image, str, Optional[float]]:
        settings = get_settings()
        raw_url = (settings.MODAL_TRYON_URL or "").strip().rstrip("/")
        api_token = (settings.MODAL_API_TOKEN or "").strip()

        if not raw_url:
            raise ModalTryOnError(
                "Modal GPU service URL (MODAL_TRYON_URL) is not configured in backend/.env.",
                code="modal_not_configured",
            )
        endpoint_url = raw_url if raw_url.endswith("/try-on") else f"{raw_url}/try-on"
        if not api_token:
            raise ModalTryOnError(
                "Modal secret token (MODAL_API_TOKEN) is not configured in backend/.env.",
                code="auth_error",
            )

        person_buf = io.BytesIO()
        garment_buf = io.BytesIO()
        person_image.convert("RGB").save(person_buf, format="PNG")
        garment_image.convert("RGB").save(garment_buf, format="PNG")

        timeout_s = max(60.0, float(settings.INFERENCE_TIMEOUT_SECONDS))
        headers = {"Authorization": f"Bearer {api_token}"}
        files = {
            "person": ("person.png", person_buf.getvalue(), "image/png"),
            "garment": ("garment.png", garment_buf.getvalue(), "image/png"),
        }
        data = {
            "category": category,
            "photo_type": garment_photo_type,
            "num_timesteps": str(int(num_timesteps)),
            "guidance_scale": str(float(guidance_scale)),
            "seed": str(int(seed)),
        }

        try:
            # Single request attempt only: never retry automatically so Modal credits are never wasted.
            with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
                resp = client.post(endpoint_url, headers=headers, files=files, data=data)
        except httpx.TimeoutException as exc:
            raise ModalTryOnError(
                f"Modal GPU inference timed out after {int(timeout_s)}s. Please try again.",
                code="timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise ModalTryOnError(
                f"Could not reach Modal GPU endpoint due to a network error: {exc.__class__.__name__}",
                code="network_error",
            ) from exc

        body_lower = (resp.text or "").lower()
        quota_keywords = ("spend limit", "usage limit", "budget", "credit", "quota", "exhausted", "billing")
        if resp.status_code == 402 or any(kw in body_lower for kw in quota_keywords):
            raise ModalTryOnError(
                "Monthly AI quota exhausted",
                code="quota_exhausted",
            )
        if resp.status_code in (401, 403):
            raise ModalTryOnError(
                "Authentication with Modal GPU service failed. Verify MODAL_API_TOKEN in backend/.env.",
                code="auth_error",
            )
        if resp.status_code == 429:
            raise ModalTryOnError(
                "Modal GPU service rate limit reached. Please wait a moment before retrying.",
                code="rate_limit",
            )
        if resp.status_code >= 500:
            raise ModalTryOnError(
                f"Modal GPU container error (HTTP {resp.status_code}). Wait a moment and retry.",
                code="modal_unavailable",
            )
        if resp.status_code != 200:
            detail = resp.text[:240]
            raise ModalTryOnError(
                f"Modal GPU service rejected request (HTTP {resp.status_code}): {detail}",
                code="modal_error",
            )

        try:
            out_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception as exc:
            raise ModalTryOnError(
                "Modal GPU service returned invalid image bytes.",
                code="modal_error",
            ) from exc

        detected_cat = resp.headers.get("X-Detected-Category") or category
        gpu_duration_hdr = resp.headers.get("X-GPU-Duration-Seconds")
        gpu_duration = float(gpu_duration_hdr) if gpu_duration_hdr else None
        return out_img, detected_cat, gpu_duration


modal_tryon_client = ModalTryOnClient()
