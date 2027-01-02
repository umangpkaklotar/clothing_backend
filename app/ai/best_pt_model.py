"""Loader and CPU garment classifier for backend/fashn-vton-1.5/best.pt."""

import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from PIL import Image
import torch
from torchvision import models, transforms

logger = logging.getLogger("app.ai.best_pt_model")

EXPECTED_CLASSES: List[Literal["tops", "bottoms", "one-pieces"]] = ["tops", "bottoms", "one-pieces"]


class BestPtModelService:
    """
    Loads backend/fashn-vton-1.5/best.pt (EfficientNet-B2) on CPU, verifies its trained
    class index mapping {0: 'tops', 1: 'bottoms', 2: 'one-pieces'}, and classifies garments.
    """

    def __init__(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self.classes: List[str] = list(EXPECTED_CLASSES)
        self.class_index_mapping: Dict[int, str] = {i: c for i, c in enumerate(EXPECTED_CLASSES)}
        self.architecture: str = "torchvision.models.efficientnet_b2"
        self.param_count: int = 0
        self.weights_path: Optional[Path] = None
        self._preprocess = transforms.Compose(
            [
                transforms.Resize(304, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(288),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def load(self, weights_path: Path) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(f"Classifier model file not found at '{weights_path}'.")

        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError(
                f"Unsupported checkpoint structure in '{weights_path}'. Expected dict with 'model' key."
            )

        state_dict = checkpoint["model"]
        raw_classes = checkpoint.get("classes")
        if not raw_classes or [str(c) for c in raw_classes] != EXPECTED_CLASSES:
            raise ValueError(
                f"Unexpected class index mapping in '{weights_path}': {raw_classes}. "
                f"Expected exact mapping {EXPECTED_CLASSES}."
            )

        classes = [str(c) for c in raw_classes]
        classifier_weight = state_dict.get("classifier.1.weight")
        if classifier_weight is None or tuple(classifier_weight.shape) != (3, 1408):
            raise ValueError(
                f"Expected EfficientNet-B2 classifier head shape (3, 1408) in '{weights_path}', "
                f"got {tuple(classifier_weight.shape) if classifier_weight is not None else None}."
            )

        net = models.efficientnet_b2(weights=None, num_classes=len(classes))
        net.load_state_dict(state_dict, strict=True)
        net.to("cpu", dtype=torch.float32)
        net.eval()

        with torch.inference_mode():
            probe = net(torch.zeros((1, 3, 288, 288), dtype=torch.float32, device="cpu"))
        if tuple(probe.shape) != (1, len(classes)):
            raise ValueError(f"Unexpected probe output shape {tuple(probe.shape)} from '{weights_path}'.")

        self.model = net
        self.classes = classes
        self.class_index_mapping = {idx: cls_name for idx, cls_name in enumerate(classes)}
        self.architecture = "torchvision.models.efficientnet_b2"
        self.param_count = int(sum(p.numel() for p in net.parameters()))
        self.weights_path = weights_path

        logger.info(
            "Loaded best.pt on CPU: arch=%s params=%s class_mapping=%s",
            self.architecture,
            self.param_count,
            self.class_index_mapping,
        )

    def unload(self) -> None:
        self.model = None

    def classify_garment_cpu(self, garment_image: Image.Image) -> Dict[str, Any]:
        """Classify garment image on CPU into 'tops', 'bottoms', or 'one-pieces'."""
        if self.model is None:
            raise RuntimeError("best.pt classifier is not loaded.")

        started = time.perf_counter()
        tensor = self._preprocess(garment_image.convert("RGB")).unsqueeze(0).to("cpu", dtype=torch.float32)
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        duration = round(time.perf_counter() - started, 3)
        prob_map = {
            self.class_index_mapping[idx]: round(float(probs[idx]), 4)
            for idx in range(len(self.classes))
            if idx < len(probs)
        }
        best_idx = int(np.argmax(probs))
        predicted_class = self.class_index_mapping.get(best_idx, "tops")
        confidence = round(float(probs[best_idx]), 4) if len(probs) else 0.0

        return {
            "predicted_class": predicted_class,
            "predicted_index": best_idx,
            "confidence": confidence,
            "probabilities": prob_map,
            "class_index_mapping": dict(self.class_index_mapping),
            "cpu_inference_seconds": duration,
        }
