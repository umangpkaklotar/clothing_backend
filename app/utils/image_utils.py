"""Low-level image encoding, decoding, EXIF, and transparency helpers."""

import io
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def open_validated_image(image_bytes: bytes) -> Tuple[Image.Image, str]:
    """
    Validate raw image bytes, verify integrity, apply EXIF orientation,
    handle transparency cleanly, and convert to RGB.

    Returns:
        (rgb_pil_image, detected_format)
    """
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Uploaded file is not a valid or readable image.") from exc

    try:
        img = Image.open(io.BytesIO(image_bytes))
        detected_format = (img.format or "JPEG").upper()
        if detected_format not in {"JPEG", "JPG", "PNG", "WEBP"}:
            raise ValueError(f"Unsupported image format '{detected_format}'. Allowed: JPG, JPEG, PNG, WEBP.")

        # Apply EXIF orientation before stripping metadata
        img = ImageOps.exif_transpose(img)

        # Handle palette / alpha channels on neutral studio background
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (248, 248, 248))
            background.paste(rgba, mask=rgba.split()[3])
            rgb_img = background
        else:
            rgb_img = img.convert("RGB")

        return rgb_img, detected_format
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode uploaded image: {exc}") from exc


def resize_aspect_preserve(image: Image.Image, max_dim: int = 1024) -> Image.Image:
    """Resize an image only if either dimension exceeds max_dim, preserving aspect ratio."""
    width, height = image.size
    if width <= max_dim and height <= max_dim:
        return image

    scale = min(max_dim / float(width), max_dim / float(height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def save_pil_image(image: Image.Image, destination: Path, fmt: str = "PNG") -> Path:
    """Save a PIL image safely to disk."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {}
    if fmt.upper() in {"JPEG", "JPG"}:
        save_kwargs = {"quality": 95, "optimize": True}
        fmt = "JPEG"
    elif fmt.upper() == "WEBP":
        save_kwargs = {"quality": 95}
    image.save(destination, format=fmt, **save_kwargs)
    return destination


def pil_to_rgb_np(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to RGB uint8 numpy array."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8)
