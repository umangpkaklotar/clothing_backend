"""Validated image preprocessing, EXIF handling, resizing, and person verification."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.utils.image_utils import open_validated_image, pil_to_rgb_np, resize_aspect_preserve


@dataclass
class ImageValidationResult:
    """Result of preprocessing and validating a user or garment image."""

    image: Image.Image
    width: int
    height: int
    detected_format: str
    person_count: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


class ImageProcessor:
    """Handles image validation, EXIF normalization, resizing, and person sanity checks."""

    MIN_DIMENSION = 192

    def __init__(self, max_image_size: int = 1024, max_upload_size_mb: int = 20) -> None:
        self.max_image_size = max_image_size
        self.max_upload_bytes = max_upload_size_mb * 1024 * 1024
        self._face_cascade = None
        cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(
            getattr(cv2, "objdetect", None), "CascadeClassifier", None
        )
        if cascade_cls is not None and hasattr(cv2, "data"):
            try:
                haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                cascade = cascade_cls(haar_path)
                if not cascade.empty():
                    self._face_cascade = cascade
            except Exception:
                self._face_cascade = None

    def validate_upload_size(self, payload: bytes) -> None:
        if len(payload) > self.max_upload_bytes:
            raise ValueError(
                f"Uploaded image exceeds maximum allowed size of {self.max_upload_bytes // (1024 * 1024)} MB."
            )

    def process_upload(
        self,
        payload: bytes,
        check_single_person: bool = False,
        pose_detector: Optional[object] = None,
    ) -> ImageValidationResult:
        """Validate raw bytes, normalize orientation/RGB, resize aspect-preserving, and check person count."""
        self.validate_upload_size(payload)
        rgb_img, detected_format = open_validated_image(payload)

        w, h = rgb_img.size
        if w < self.MIN_DIMENSION or h < self.MIN_DIMENSION:
            raise ValueError(
                f"Image resolution ({w}x{h}) is too small. Minimum required dimension is {self.MIN_DIMENSION}px."
            )

        resized = resize_aspect_preserve(rgb_img, max_dim=self.max_image_size)
        rw, rh = resized.size

        warnings: List[str] = []
        person_count: Optional[int] = None

        if check_single_person:
            person_count, person_warnings = self._check_person_count(resized, pose_detector=pose_detector)
            warnings.extend(person_warnings)

        return ImageValidationResult(
            image=resized,
            width=rw,
            height=rh,
            detected_format=detected_format,
            person_count=person_count,
            warnings=warnings,
        )

    def _check_person_count(
        self,
        image: Image.Image,
        pose_detector: Optional[object] = None,
    ) -> Tuple[Optional[int], List[str]]:
        """Best-effort single-person check via DWPose detector or Haar frontal face fallback."""
        warnings: List[str] = []
        rgb_np = pil_to_rgb_np(image)

        if pose_detector is not None and hasattr(pose_detector, "pose_estimation"):
            try:
                bgr_np = rgb_np[..., ::-1].copy()
                candidate, subset = pose_detector.pose_estimation(bgr_np)
                num_people = int(candidate.shape[0]) if candidate is not None and len(candidate.shape) >= 1 else 0
                if num_people == 0:
                    warnings.append(
                        "No clear human pose detected. Please upload a well-lit photo showing your upper/full body."
                    )
                elif num_people > 1:
                    warnings.append(
                        f"Detected {num_people} people in the photo. Virtual try-on works best with a single person centered in frame."
                    )
                return num_people, warnings
            except Exception:
                pass

        # Lightweight Haar cascade fallback when full DWPose is not loaded
        if self._face_cascade is not None and not self._face_cascade.empty():
            gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
            )
            face_count = len(faces)
            if face_count > 1:
                warnings.append(
                    f"Detected {face_count} faces in the photo. Please use a single-person photograph for best accuracy."
                )
            return face_count if face_count > 0 else None, warnings

        return None, warnings
