"""Virtual Try-On inference router: dispatches to Modal T4 GPU remotely (no local laptop model execution)."""

from dataclasses import dataclass, field
import logging
import time
from typing import Any, Callable, Dict, List, Literal, Optional

from PIL import Image
import torch

from app.core.config import get_settings
from app.utils.image_utils import pil_to_rgb_np
from .clothing_segmentation import ClothingSegmentationService
from .face_preservation import FacePreservationService
from .human_parsing import HumanParsingService
from .modal_tryon import modal_tryon_client
from .model_loader import TryOnCancelledError, get_system_memory_info, model_manager

logger = logging.getLogger("app.ai.virtual_tryon")

ProgressCallback = Optional[Callable[[str, Optional[int], Optional[int], Optional[int]], None]]
CancelCheck = Optional[Callable[[], bool]]


@dataclass
class TryOnExecutionOutput:
    """Output container for a completed virtual try-on run."""

    final_image: Image.Image
    raw_generated_image: Image.Image
    warnings: List[str] = field(default_factory=list)
    preservation_metrics: Dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0


class VirtualTryOnEngine:
    """Dispatches Virtual Try-On to Modal T4 GPU (or local pipeline only when AI_PROVIDER=local)."""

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
        category: Literal["tops", "bottoms", "one-pieces", "auto"],
        garment_photo_type: Literal["model", "flat-lay"],
        num_timesteps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 42,
        progress_callback: ProgressCallback = None,
        cancel_check: CancelCheck = None,
    ) -> TryOnExecutionOutput:
        def _check_cancel() -> None:
            if cancel_check is not None and cancel_check():
                raise TryOnCancelledError("Try-on generation cancelled by user.")

        _check_cancel()
        settings = get_settings()
        start_time = time.perf_counter()

        # Remote Modal T4 GPU path: never load or execute heavy models on the local laptop
        if settings.ai_provider == "modal":
            if progress_callback:
                progress_callback(
                    f"Sending images securely to Modal T4 GPU ({num_timesteps} steps)",
                    None,
                    0,
                    num_timesteps,
                )
            out_img, detected_cat, gpu_duration = modal_tryon_client.predict(
                person_image=person_image,
                garment_image=garment_image,
                category=category,
                garment_photo_type=garment_photo_type,
                num_timesteps=num_timesteps,
                guidance_scale=guidance_scale,
                seed=seed,
            )
            _check_cancel()
            duration = round(time.perf_counter() - start_time, 2)
            return TryOnExecutionOutput(
                final_image=out_img,
                raw_generated_image=out_img,
                warnings=[],
                preservation_metrics={
                    "provider": "modal",
                    "device": "modal-t4",
                    "detected_category": detected_cat,
                    "catalog_category": category,
                    "gpu_duration_seconds": gpu_duration,
                    "num_timesteps": num_timesteps,
                    "seed": seed,
                },
                duration_seconds=duration,
            )

        # Explicit local fallback (disabled when AI_PROVIDER=modal)
        if not model_manager.loaded:
            raise RuntimeError(model_manager.availability_message)

        warnings: List[str] = []
        if progress_callback:
            progress_callback("Loading local models", None, 0, num_timesteps)

        model_manager.ensure_loaded()
        pipeline = model_manager.pipeline
        if pipeline is None:
            raise RuntimeError("Local FASHN-VTON 1.5 pipeline failed to initialize.")

        _check_cancel()
        person_rgb = person_image.convert("RGB")
        garment_rgb = garment_image.convert("RGB")

        detected_category: Literal["tops", "bottoms", "one-pieces"] = (
            category if category in ("tops", "bottoms", "one-pieces") else "tops"
        )
        if category == "auto" and model_manager.best_pt_service.model is not None:
            cls_result = model_manager.best_pt_service.classify_garment_cpu(garment_rgb)
            pred = cls_result["predicted_class"]
            if pred in ("tops", "bottoms", "one-pieces"):
                detected_category = pred  # type: ignore[assignment]

        hp_service = self._get_hp_service()
        orig_np = pil_to_rgb_np(person_rgb)
        orig_parsing = hp_service.parse(orig_np)
        face_detection = self.face_service.detect_face_and_identity(orig_np, orig_parsing)
        warnings.extend(face_detection.warnings)

        def on_diffusion_step(step_num: int, total_steps: int, step_dur: float) -> None:
            if progress_callback:
                pct = max(1, min(99, int(round((step_num / max(1, total_steps)) * 100))))
                progress_callback(
                    f"Generating outfit: step {step_num}/{total_steps} ({step_dur:.1f}s/step)",
                    pct,
                    step_num,
                    total_steps,
                )

        if hasattr(pipeline, "_step_callback"):
            pipeline._step_callback = on_diffusion_step
        if hasattr(pipeline, "_cancel_check"):
            pipeline._cancel_check = cancel_check

        try:
            with torch.inference_mode():
                result = pipeline(
                    person_image=person_rgb,
                    garment_image=garment_rgb,
                    category=detected_category,
                    garment_photo_type=garment_photo_type,
                    num_samples=1,
                    num_timesteps=num_timesteps,
                    guidance_scale=guidance_scale,
                    seed=seed,
                    segmentation_free=True,
                )
        except TryOnCancelledError:
            raise
        except (MemoryError, OSError) as exc:
            mem = get_system_memory_info()
            raise MemoryError(
                f"Insufficient system memory (free RAM: {mem['available_ram_gb']}/{mem['total_ram_gb']} GB): {exc}"
            ) from exc
        finally:
            if hasattr(pipeline, "_step_callback"):
                pipeline._step_callback = None
            if hasattr(pipeline, "_cancel_check"):
                pipeline._cancel_check = None

        raw_generated_image = result.images[0].convert("RGB")
        gen_np = pil_to_rgb_np(raw_generated_image)
        aligned_gen_np = self.face_service.ensure_aligned_coordinates(orig_np, gen_np)
        gen_parsing = hp_service.parse(aligned_gen_np)

        composite_masks = self.clothing_service.build_category_editable_mask(
            category=detected_category,
            orig_parsing=orig_parsing,
            face_detection=face_detection,
            gen_parsing=gen_parsing,
        )
        final_np = self.clothing_service.composite_images(orig_np, aligned_gen_np, composite_masks)
        metrics = self.face_service.compute_preservation_metrics(
            original_np=orig_np,
            composited_np=final_np,
            face_detection=face_detection,
            editable_mask=composite_masks.editable_mask,
        )
        metrics["provider"] = "local"
        metrics["detected_category"] = detected_category
        metrics["num_timesteps"] = num_timesteps
        metrics["seed"] = seed

        duration = round(time.perf_counter() - start_time, 2)
        return TryOnExecutionOutput(
            final_image=Image.fromarray(final_np, mode="RGB"),
            raw_generated_image=raw_generated_image,
            warnings=warnings,
            preservation_metrics=metrics,
            duration_seconds=duration,
        )


virtual_tryon_engine = VirtualTryOnEngine()
