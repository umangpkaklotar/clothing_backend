"""Category-specific clothing segmentation, sleeve-aware editable masks, and soft compositing."""

from dataclasses import dataclass
import logging
from typing import Literal, Optional, Tuple

import cv2
import numpy as np
from fashn_vton.preprocessing.masks import create_contour_following_mask, dilate_mask

from .face_preservation import FaceDetectionResult
from .human_parsing import HumanParsingResult

logger = logging.getLogger("app.ai.clothing_segmentation")


@dataclass
class CompositeMasks:
    """Editable and preservation masks in aligned image coordinates."""

    editable_mask: np.ndarray  # (H, W) bool
    soft_alpha: np.ndarray  # (H, W, 1) float32 in [0.0, 1.0]


class ClothingSegmentationService:
    """
    Builds category-aware editable masks and blends only the target garment region
    back onto the original image with soft edges while preserving face, hair, hands,
    background, and non-target clothing.
    """

    def build_category_editable_mask(
        self,
        category: Literal["tops", "bottoms", "one-pieces"],
        orig_parsing: HumanParsingResult,
        face_detection: FaceDetectionResult,
        gen_parsing: Optional[HumanParsingResult] = None,
    ) -> CompositeMasks:
        h, w = orig_parsing.height, orig_parsing.width
        scale = max(0.5, h / 864.0)

        # Target regions based on FASHN VTON category and actual fashn_human_parser labels
        if category == "tops":
            orig_target = orig_parsing.mask_for("top", "torso", "arms", "scarf")
            gen_target = gen_parsing.mask_for("top", "torso", "arms", "scarf") if gen_parsing else np.zeros((h, w), dtype=bool)
            # Protect lower clothing and extremities when trying on a top
            non_target_clothing = orig_parsing.mask_for("pants", "skirt", "legs", "feet")
            if gen_parsing is not None:
                # Keep original trousers/skirt untouched unless generated top naturally drapes slightly over belt
                non_target_clothing = non_target_clothing & ~gen_parsing.mask_for("top")
        elif category == "bottoms":
            orig_target = orig_parsing.mask_for("pants", "skirt", "belt", "legs")
            gen_target = gen_parsing.mask_for("pants", "skirt", "belt", "legs") if gen_parsing else np.zeros((h, w), dtype=bool)
            # Protect upper clothing when trying on bottoms
            non_target_clothing = orig_parsing.mask_for("top", "arms", "scarf", "feet")
            if gen_parsing is not None:
                non_target_clothing = non_target_clothing & ~gen_parsing.mask_for("pants", "skirt")
        else:  # "one-pieces"
            orig_target = orig_parsing.mask_for("top", "dress", "skirt", "pants", "belt", "torso", "arms", "legs")
            gen_target = (
                gen_parsing.mask_for("top", "dress", "skirt", "pants", "belt", "torso", "arms", "legs")
                if gen_parsing
                else np.zeros((h, w), dtype=bool)
            )
            non_target_clothing = orig_parsing.mask_for("feet")

        union_target = orig_target | gen_target

        # Fallback if segmentation found almost nothing (avoid silently corrupting image)
        if np.count_nonzero(union_target) < 100:
            logger.warning("Target clothing segmentation sparse for category=%s; falling back to torso heuristic", category)
            union_target = self._fallback_body_region(h, w, category)

        # Allow natural garment & sleeve expansion via contour-following dilation
        brush_radius = max(8, int(round(16 * scale)))
        expanded_mask = create_contour_following_mask(
            union_target,
            brush_radius=brush_radius,
            smoothing_sigma=brush_radius / 2.5,
            keep_holes=False,
        )

        # Strictly exclude face, hair, headwear, eyewear, jewelry, hands, and non-target clothing
        hands_mask = orig_parsing.mask_for("hands")
        protected_mask = face_detection.identity_mask | hands_mask | non_target_clothing

        # Erode protected face core slightly less? No: keep full face/hair protected,
        # and ensure inner facial core is never altered even by feathering.
        editable_mask = expanded_mask & ~protected_mask

        # Compute soft Gaussian-feathered alpha mask
        feather_sigma = max(2.5, 4.5 * scale)
        alpha = cv2.GaussianBlur(
            editable_mask.astype(np.float32),
            (0, 0),
            sigmaX=feather_sigma,
            sigmaY=feather_sigma,
            borderType=cv2.BORDER_REPLICATE,
        )

        # Clamp non-editable outer background and core facial pixels strictly to 0.0
        # so pixels outside the final editable mask & inside the face remain exact.
        hard_zero_outer = ~dilate_mask(editable_mask, kernel=(max(3, int(7 * scale)), max(3, int(7 * scale))))
        alpha[hard_zero_outer] = 0.0
        alpha[face_detection.face_mask] = 0.0
        alpha[face_detection.identity_mask] = np.minimum(alpha[face_detection.identity_mask], 0.05)

        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        return CompositeMasks(editable_mask=editable_mask, soft_alpha=alpha)

    @staticmethod
    def _fallback_body_region(h: int, w: int, category: str) -> np.ndarray:
        mask = np.zeros((h, w), dtype=bool)
        if category == "tops":
            mask[int(h * 0.22) : int(h * 0.62), int(w * 0.20) : int(w * 0.80)] = True
        elif category == "bottoms":
            mask[int(h * 0.48) : int(h * 0.92), int(w * 0.22) : int(w * 0.78)] = True
        else:
            mask[int(h * 0.22) : int(h * 0.90), int(w * 0.20) : int(w * 0.80)] = True
        return mask

    @staticmethod
    def composite_images(
        original_np: np.ndarray,
        generated_np: np.ndarray,
        masks: CompositeMasks,
    ) -> np.ndarray:
        """Blend generated clothing onto the original image using the soft preservation alpha mask."""
        alpha = masks.soft_alpha
        blended = (
            alpha * generated_np.astype(np.float32)
            + (1.0 - alpha) * original_np.astype(np.float32)
        )
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)
