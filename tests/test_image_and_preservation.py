"""Tests for image validation, EXIF/transparency handling, and automatic face/clothing preservation."""

import io
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
from PIL import Image
import pytest

from app.ai.clothing_segmentation import ClothingSegmentationService
from app.ai.face_preservation import FacePreservationService
from app.ai.human_parsing import HumanParsingService, LABELS_TO_IDS
from app.ai.image_processor import ImageProcessor


def _make_png_bytes(width: int, height: int, mode: str = "RGB", color=(120, 140, 160)) -> bytes:
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_image_validation_and_aspect_preserving_resize():
    processor = ImageProcessor(max_image_size=1024, max_upload_size_mb=5)
    raw = _make_png_bytes(1600, 800, mode="RGBA", color=(200, 50, 50, 128))
    result = processor.process_upload(raw, check_single_person=False)

    assert result.image.mode == "RGB"
    assert result.width == 1024
    assert result.height == 512  # 2:1 aspect ratio strictly preserved


def test_image_validation_rejects_corrupt_and_small_images():
    processor = ImageProcessor(max_image_size=1024, max_upload_size_mb=5)

    with pytest.raises(ValueError):
        processor.process_upload(b"not-an-image-bytes")

    tiny = _make_png_bytes(64, 64)
    with pytest.raises(ValueError):
        processor.process_upload(tiny)


def test_automatic_face_and_clothing_preservation():
    h, w = 512, 384
    rng = np.random.default_rng(7)
    original_np = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)

    # Construct synthetic generated image with different colors everywhere
    generated_np = np.full((h, w, 3), 240, dtype=np.uint8)

    # Build segmentation map using actual fashn_human_parser label IDs
    seg_map = np.zeros((h, w), dtype=np.int64)
    seg_map[40:110, 150:230] = LABELS_TO_IDS["face"]
    seg_map[20:60, 140:240] = LABELS_TO_IDS["hair"]
    seg_map[130:290, 120:260] = LABELS_TO_IDS["top"]
    seg_map[140:270, 90:120] = LABELS_TO_IDS["arms"]
    seg_map[140:270, 260:290] = LABELS_TO_IDS["arms"]
    seg_map[290:470, 125:255] = LABELS_TO_IDS["pants"]

    parsing = HumanParsingService.from_seg_map(seg_map)
    face_service = FacePreservationService()
    clothing_service = ClothingSegmentationService()

    face_det = face_service.detect_face_and_identity(original_np, parsing)
    assert face_det.face_detected is True
    assert face_det.face_box is not None

    masks = clothing_service.build_category_editable_mask(
        category="tops",
        orig_parsing=parsing,
        face_detection=face_det,
        gen_parsing=parsing,
    )
    composited = clothing_service.composite_images(original_np, generated_np, masks)

    metrics = face_service.compute_preservation_metrics(
        original_np=original_np,
        composited_np=composited,
        face_detection=face_det,
        editable_mask=masks.editable_mask,
    )

    # Core facial pixels must be 100% preserved (MAE == 0)
    assert metrics["face_mae"] == 0.0
    assert metrics["face_pixel_preserved_pct"] == 100.0
    # Trousers ('pants') must not be part of editable mask when trying on 'tops'
    pants_mask = parsing.mask_for("pants")
    assert not np.any(masks.editable_mask & pants_mask)
    # Center of top must be updated toward generated garment
    assert np.mean(composited[180:240, 160:220]) > 220
