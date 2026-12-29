"""Automatic face detection, head/hair protection, and identity preservation metrics."""

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .human_parsing import HumanParsingResult, IDENTITY_LABELS

logger = logging.getLogger("app.ai.face_preservation")


@dataclass
class FaceDetectionResult:
    """Automatic face and identity region detection output."""

    face_detected: bool
    face_mask: np.ndarray  # Strict facial skin/features mask (H, W) bool
    identity_mask: np.ndarray  # Face + hair + headwear + eyewear (H, W) bool
    face_box: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    warnings: List[str]


class FacePreservationService:
    """Detects facial regions automatically without manual boxes and validates identity preservation."""

    def __init__(self) -> None:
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

    def detect_face_and_identity(
        self,
        rgb_np: np.ndarray,
        parsing: HumanParsingResult,
    ) -> FaceDetectionResult:
        h, w = rgb_np.shape[:2]
        warnings: List[str] = []

        face_seg_mask = parsing.mask_for("face")
        identity_seg_mask = parsing.mask_for(*IDENTITY_LABELS)
        # Keep bag out of facial identity mask; focus on head/face/hair/hat/glasses/jewelry
        head_identity_mask = parsing.mask_for("face", "hair", "hat", "glasses")

        face_pixels = int(np.count_nonzero(face_seg_mask))
        min_face_pixels = max(64, int(0.0015 * h * w))

        face_box: Optional[Tuple[int, int, int, int]] = None
        if face_pixels >= min_face_pixels:
            ys, xs = np.where(face_seg_mask)
            x1, y1 = int(xs.min()), int(ys.min())
            x2, y2 = int(xs.max()), int(ys.max())
            face_box = (x1, y1, x2 - x1 + 1, y2 - y1 + 1)
            face_detected = True
        else:
            # Cross-check with Haar frontal face detector in case parser missed face
            haar_box = self._detect_haar_face(rgb_np)
            if haar_box is not None:
                hx, hy, hw, hh = haar_box
                haar_mask = np.zeros((h, w), dtype=bool)
                # Elliptical mask inside Haar box to avoid sharp rectangle seams
                center = (hx + hw // 2, hy + hh // 2)
                axes = (max(1, int(hw * 0.45)), max(1, int(hh * 0.52)))
                cv2.ellipse(haar_mask.view(np.uint8), center, axes, 0, 0, 360, 1, -1)
                face_seg_mask = face_seg_mask | haar_mask
                head_identity_mask = head_identity_mask | haar_mask
                face_box = haar_box
                face_detected = True
            else:
                face_detected = False
                warnings.append(
                    "Could not clearly detect a face in your uploaded photo. "
                    "For best facial preservation, upload a clear front-facing photo with visible face and shoulders."
                )

        # Also preserve accessories around head/identity if present
        combined_identity = identity_seg_mask | head_identity_mask

        return FaceDetectionResult(
            face_detected=face_detected,
            face_mask=face_seg_mask,
            identity_mask=combined_identity,
            face_box=face_box,
            warnings=warnings,
        )

    def _detect_haar_face(self, rgb_np: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self._face_cascade is None or self._face_cascade.empty():
            return None
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(36, 36),
        )
        if len(faces) == 0:
            return None
        # Choose largest detected face
        areas = [int(fw) * int(fh) for (_, _, fw, fh) in faces]
        best = faces[int(np.argmax(areas))]
        return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))

    @staticmethod
    def ensure_aligned_coordinates(
        original_np: np.ndarray,
        generated_np: np.ndarray,
    ) -> np.ndarray:
        """Verify and align generated image coordinates to match the original image dimensions."""
        oh, ow = original_np.shape[:2]
        gh, gw = generated_np.shape[:2]
        if (oh, ow) == (gh, gw):
            return generated_np
        logger.info("Aligning generated output (%dx%d) to original dimensions (%dx%d)", gw, gh, ow, oh)
        return cv2.resize(generated_np, (ow, oh), interpolation=cv2.INTER_LANCZOS4)

    @staticmethod
    def compute_preservation_metrics(
        original_np: np.ndarray,
        composited_np: np.ndarray,
        face_detection: FaceDetectionResult,
        editable_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute quantitative pixel-preservation checks for face and non-editable background."""
        metrics: Dict[str, Any] = {
            "face_detected": face_detection.face_detected,
            "face_box": list(face_detection.face_box) if face_detection.face_box else None,
            "coordinates_aligned": original_np.shape == composited_np.shape,
        }

        if np.any(face_detection.face_mask):
            orig_face = original_np[face_detection.face_mask].astype(np.float32)
            comp_face = composited_np[face_detection.face_mask].astype(np.float32)
            face_mae = float(np.mean(np.abs(orig_face - comp_face)))
            metrics["face_mae"] = round(face_mae, 4)
            metrics["face_pixel_preserved_pct"] = round(max(0.0, 100.0 * (1.0 - face_mae / 255.0)), 2)
        else:
            metrics["face_mae"] = None
            metrics["face_pixel_preserved_pct"] = None

        non_editable = ~editable_mask
        if np.any(non_editable):
            orig_bg = original_np[non_editable].astype(np.float32)
            comp_bg = composited_np[non_editable].astype(np.float32)
            bg_mae = float(np.mean(np.abs(orig_bg - comp_bg)))
            metrics["outside_mask_mae"] = round(bg_mae, 4)
        else:
            metrics["outside_mask_mae"] = None

        return metrics
