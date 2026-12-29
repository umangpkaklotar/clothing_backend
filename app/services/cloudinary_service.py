"""Reusable Cloudinary media storage with SSRF-safe remote download and rollback cleanup."""

import io
import ipaddress
import logging
import socket
from typing import Dict, List, Optional
from urllib.parse import urlparse
import uuid

import cloudinary
import cloudinary.uploader
import httpx
from PIL import Image

from app.core.config import get_settings
from app.utils.image_utils import open_validated_image, resize_aspect_preserve

logger = logging.getLogger("app.services.cloudinary")

MAX_REMOTE_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_REMOTE_SCHEMES = {"http", "https"}


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        return not (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return False


def validate_safe_remote_url(url: str) -> str:
    """Block SSRF against private networks, localhost, and cloud metadata IPs."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_REMOTE_SCHEMES or not parsed.netloc:
        raise ValueError("Image URL must use http:// or https:// with a valid hostname.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid image URL hostname.")
    lower_host = hostname.lower()
    if lower_host in {"localhost", "127.0.0.1", "0.0.0.0", "::1", "169.254.169.254"}:
        raise ValueError("Private or loopback image URLs are not permitted.")

    try:
        addr_info = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve image hostname '{hostname}'.") from exc

    resolved_ips = {info[4][0] for info in addr_info if info and info[4]}
    if not resolved_ips or any(not _is_public_ip(ip) for ip in resolved_ips):
        raise ValueError("Image URL resolves to a restricted or non-public IP address.")

    return cleaned


class CloudinaryStorageService:
    """Server-side Cloudinary upload, optimization, replacement, and cleanup."""

    def __init__(self) -> None:
        self._configured = False
        self._configure()

    def _configure(self) -> None:
        settings = get_settings()
        if settings.cloudinary_enabled:
            cloudinary.config(
                cloud_name=settings.CLOUDINARY_CLOUD_NAME,
                api_key=settings.CLOUDINARY_API_KEY,
                api_secret=settings.CLOUDINARY_API_SECRET,
                secure=True,
            )
            self._configured = True
        else:
            self._configured = False

    @property
    def enabled(self) -> bool:
        if not self._configured:
            self._configure()
        return self._configured

    def upload_pil_image(
        self,
        image: Image.Image,
        *,
        folder: str,
        public_name: Optional[str] = None,
    ) -> Dict[str, str]:
        """Upload a validated RGB PIL image to Cloudinary and return {image_url, public_id}."""
        if not self.enabled:
            raise RuntimeError("Cloudinary credentials are not configured on the backend.")

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        buf.seek(0)

        pid = public_name or uuid.uuid4().hex
        res = cloudinary.uploader.upload(
            buf,
            folder=folder,
            public_id=pid,
            resource_type="image",
            overwrite=True,
            quality="auto:good",
            fetch_format="auto",
        )
        return {
            "image_url": res["secure_url"],
            "public_id": res["public_id"],
        }

    def upload_bytes(
        self,
        payload: bytes,
        *,
        folder: str,
        max_dim: int = 1280,
        public_name: Optional[str] = None,
    ) -> Dict[str, str]:
        """Validate image bytes, EXIF-normalize, resize, and upload to Cloudinary."""
        img, _ = open_validated_image(payload)
        img = resize_aspect_preserve(img, max_dim=max_dim)
        return self.upload_pil_image(img, folder=folder, public_name=public_name)

    def download_and_upload_remote_url(
        self,
        url: str,
        *,
        folder: str,
        max_dim: int = 1280,
    ) -> Dict[str, str]:
        """SSRF-safe remote image fetch -> Pillow validation -> Cloudinary upload."""
        safe_url = validate_safe_remote_url(url)
        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            resp = client.get(safe_url)
            # Allow at most 2 safe redirects
            redirects = 0
            while resp.is_redirect and redirects < 2:
                location = resp.headers.get("location")
                if not location:
                    break
                safe_next = validate_safe_remote_url(location)
                resp = client.get(safe_next)
                redirects += 1

            if resp.status_code >= 400:
                raise ValueError(f"Failed to fetch remote image (HTTP {resp.status_code}).")
            if len(resp.content) > MAX_REMOTE_IMAGE_BYTES:
                raise ValueError("Remote image exceeds maximum 15 MB download limit.")
            return self.upload_bytes(resp.content, folder=folder, max_dim=max_dim)

    def delete_image(self, public_id: Optional[str]) -> bool:
        if not public_id or not self.enabled:
            return False
        try:
            res = cloudinary.uploader.destroy(public_id, resource_type="image")
            return res.get("result") in {"ok", "not found"}
        except Exception as exc:
            logger.warning("Failed to delete Cloudinary asset '%s': %s", public_id, exc)
            return False

    def cleanup_uploaded(self, assets: List[Dict[str, str]]) -> None:
        """Compensating cleanup if a database write fails after Cloudinary uploads."""
        for asset in assets:
            self.delete_image(asset.get("public_id"))

    @staticmethod
    def seller_logo_folder(seller_id: str) -> str:
        return f"clothing_website/sellers/{seller_id}/logo"

    @staticmethod
    def seller_product_folder(seller_id: str, product_id: str) -> str:
        return f"clothing_website/sellers/{seller_id}/products/{product_id}"

    @staticmethod
    def user_tryon_folder(user_id: str) -> str:
        return f"clothing_website/tryon/{user_id}"


cloudinary_service = CloudinaryStorageService()
