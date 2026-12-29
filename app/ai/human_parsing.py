"""Human body and clothing parsing wrapper using fashn-human-parser."""

from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional

from fashn_human_parser import (
    BODY_COVERAGE_TO_LABELS,
    CATEGORY_TO_BODY_COVERAGE,
    FashnHumanParser,
    IDENTITY_LABELS,
    LABELS_TO_IDS,
)
import numpy as np
import torch

logger = logging.getLogger("app.ai.human_parsing")

IDS_TO_LABELS: Dict[int, str] = {idx: name for name, idx in LABELS_TO_IDS.items()}


@dataclass
class HumanParsingResult:
    """Structured segmentation output from FashnHumanParser."""

    seg_map: np.ndarray  # (H, W) uint8/int64 label IDs
    height: int
    width: int
    pixel_counts: Dict[str, int]

    def mask_for(self, *labels: str) -> np.ndarray:
        ids = [LABELS_TO_IDS[lbl] for lbl in labels if lbl in LABELS_TO_IDS]
        if not ids:
            return np.zeros((self.height, self.width), dtype=bool)
        return np.isin(self.seg_map, ids)

    def has_label(self, label: str, min_pixels: int = 50) -> bool:
        return self.pixel_counts.get(label, 0) >= min_pixels


class HumanParsingService:
    """Provides human parsing using the official FashnHumanParser labels."""

    def __init__(self, hp_model: Optional[Any] = None) -> None:
        self._hp_model = hp_model

    def set_model(self, hp_model: Any) -> None:
        self._hp_model = hp_model

    def _ensure_model(self) -> Any:
        if self._hp_model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("Initializing FashnHumanParser on device=%s", device)
            self._hp_model = FashnHumanParser(device=device)
        return self._hp_model

    def parse(self, rgb_np: np.ndarray) -> HumanParsingResult:
        model = self._ensure_model()
        seg_map = model.predict(rgb_np)
        return self.from_seg_map(seg_map)

    @staticmethod
    def from_seg_map(seg_map: np.ndarray) -> HumanParsingResult:
        h, w = seg_map.shape[:2]
        unique_ids, counts = np.unique(seg_map, return_counts=True)
        pixel_counts: Dict[str, int] = {lbl: 0 for lbl in LABELS_TO_IDS}
        for uid, cnt in zip(unique_ids.tolist(), counts.tolist()):
            lbl = IDS_TO_LABELS.get(int(uid))
            if lbl is not None:
                pixel_counts[lbl] = int(cnt)
        return HumanParsingResult(
            seg_map=seg_map,
            height=h,
            width=w,
            pixel_counts=pixel_counts,
        )


__all__ = [
    "BODY_COVERAGE_TO_LABELS",
    "CATEGORY_TO_BODY_COVERAGE",
    "IDENTITY_LABELS",
    "IDS_TO_LABELS",
    "LABELS_TO_IDS",
    "HumanParsingResult",
    "HumanParsingService",
]
