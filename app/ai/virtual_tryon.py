"""End-to-end FASHN VTON v1.5 inference (local CUDA or HF ZeroGPU) with face & clothing preservation."""

from dataclasses import dataclass, field
import logging
import time
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from PIL import Image
import torch

from app.core.config import get_settings
from app.utils.image_utils import pil_to_rgb_np
from .clothing_segmentation import ClothingSegmentationService
from .face_preservation import FacePreservationService
from .human_parsing import HumanParsingService
from .model_loader import model_manager
from .remote_tryon import ProgressCallback, remote_tryon_client

logger = logging.getLogger("app.ai.virtual_tryon")


@dataclass
class TryOnExecutionOutput:
    """Output container for a completed virtual try-on run."""

    final_image: Image.Image
    raw_generated_image: Image.Image
    warnings: List[str] = field(default_factory=list)
    preservation_metrics: Dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0


class VirtualTryOnEngine:
    """Coordinates local or remote FASHN VTON v1.5 generation and automatic identity preservation."""

    def __init__(self) -> None:
        self.face_service = FacePreservationService()
        self.clothing_service = ClothingSegmentationService()
        self._cpu_hp_service: Optional[HumanParsingService] = None

    def _get_hp_service(self) -> HumanParsingService:
        if model_manager.pipeline is not None and getattr(model_manager.pipeline, "hp_model", None) is not None:
            return HumanParsingService(hp_model=model_manager.pipeline.hp_model)
        if self._cpu_hp_service is None:
            self._cpu_hp_service = HumanParsingService()
        return self._cpu_hp_service

    def run_inference(
        self,
        *,
        person_image: Image.Image,
        garment_image: Image.Image,
        category: Literal["tops", "bottoms", "one-pieces"],
        garment_photo_type: Literal["model", "flat-lay"],
        num_timesteps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 42,
        progress_callback: ProgressCallback = None,
    ) -> TryOnExecutionOutput:
        if not model_manager.loaded:
            raise RuntimeError(model_manager.availability_message)

        settings = get_settings()
        provider = model_manager.provider
        if provider == "local" and model_manager.pipeline is None:
            raise RuntimeError(model_manager.availability_message)

        hp_service = self._get_hp_service()

        person_rgb = person_image.convert("RGB")
        garment_rgb = garment_image.convert("RGB")
        orig_np = pil_to_rgb_np(person_rgb)

        start_time = time.perf_counter()
        warnings: List[str] = []

        if progress_callback:
            progress_callback("Detecting face and body regions", 12)

        # 1. Parse original person image & detect face automatically before generation
        orig_parsing = hp_service.parse(orig_np)
        face_detection = self.face_service.detect_face_and_identity(orig_np, orig_parsing)
        warnings.extend(face_detection.warnings)

        if (
            not orig_parsing.has_label("top", 20)
            and not orig_parsing.has_label("dress", 20)
            and not orig_parsing.has_label("pants", 20)
            and not orig_parsing.has_label("torso", 20)
        ):
            warnings.append(
                "Body clothing regions were only weakly detected. Ensure upper body and outfit are clearly visible."
            )

        # 2. Synthesize garment try-on using configured provider (remote Hugging Face ZeroGPU or local CUDA)
        if provider == "huggingface":
            raw_generated_image = remote_tryon_client.predict(
                person_image=person_rgb,
                garment_image=garment_rgb,
                category=category,
                garment_photo_type=garment_photo_type,
                num_timesteps=num_timesteps,
                guidance_scale=guidance_scale,
                seed=seed,
                segmentation_free=True,
                progress_callback=progress_callback,
            )
        else:
            if progress_callback:
                progress_callback(f"Running local FASHN VTON v1.5 ({num_timesteps} steps)", 50)
            pipeline = model_manager.pipeline
            try:
                with torch.inference_mode():
                    result = pipeline(
                        person_image=person_rgb,
                        garment_image=garment_rgb,
                        category=category,
                        garment_photo_type=garment_photo_type,
                        num_samples=1,
                        num_timesteps=num_timesteps,
                        guidance_scale=guidance_scale,
                        seed=seed,
                        segmentation_free=True,
                    )
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    "GPU ran out of memory (CUDA OOM) during virtual try-on. "
                    "Please wait a moment and retry with Fast Preview (20 steps)."
                ) from exc

            if not result.images:
                raise RuntimeError("FASHN VTON pipeline returned no output images.")
            raw_generated_image = result.images[0].convert("RGB")

        if progress_callback:
            progress_callback("Preserving original face and background", 90)

        gen_np = pil_to_rgb_np(raw_generated_image)

        # 3. Verify & align output coordinates to original image before compositing
        aligned_gen_np = self.face_service.ensure_aligned_coordinates(orig_np, gen_np)

        # 4. Parse generated output so sleeve/garment expansions are included in editable mask
        gen_parsing = hp_service.parse(aligned_gen_np)

        # 5. Build category-specific editable mask & composite with soft edge blending
        composite_masks = self.clothing_service.build_category_editable_mask(
            category=category,
            orig_parsing=orig_parsing,
            face_detection=face_detection,
            gen_parsing=gen_parsing,
        )
        final_np = self.clothing_service.composite_images(orig_np, aligned_gen_np, composite_masks)

        # 6. Compute face & non-editable pixel preservation metrics
        metrics = self.face_service.compute_preservation_metrics(
            original_np=orig_np,
            composited_np=final_np,
            face_detection=face_detection,
            editable_mask=composite_masks.editable_mask,
        )
        metrics["provider"] = provider
        metrics["max_image_size"] = settings.MAX_IMAGE_SIZE
        metrics["num_timesteps"] = num_timesteps
        metrics["seed"] = seed

        duration = round(time.perf_counter() - start_time, 2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return TryOnExecutionOutput(
            final_image=Image.fromarray(final_np, mode="RGB"),
            raw_generated_image=raw_generated_image,
            warnings=warnings,
            preservation_metrics=metrics,
            duration_seconds=duration,
        )


virtual_tryon_engine = VirtualTryOnEngine()
