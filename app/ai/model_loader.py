"""Singleton lifecycle loader supporting local CUDA GPU and Hugging Face ZeroGPU providers."""

import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, Optional

import torch

from app.core.config import get_settings

logger = logging.getLogger("app.ai.model_loader")


class ModelManager:
    """Manages local FASHN VTON v1.5 pipeline or remote Hugging Face ZeroGPU readiness."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pipeline: Optional[Any] = None
        self.provider: str = get_settings().ai_provider
        self.space_id: Optional[str] = None
        self.loaded: bool = False
        self.cuda_available: bool = torch.cuda.is_available()
        self.device: str = "cpu"
        self.dtype: str = "float32"
        self.weights_path: Path = get_settings().resolved_model_weights_path
        self.weights_present: bool = False
        self.dwpose_present: bool = False
        self.human_parser_ready: bool = False
        self.hf_token_configured: bool = False
        self.gradio_client_version: Optional[str] = None
        self.error: Optional[str] = None
        self.availability_message: str = "Model has not been initialized yet."

    def check_weight_files(self) -> Dict[str, bool]:
        settings = get_settings()
        self.weights_path = settings.resolved_model_weights_path
        model_file = self.weights_path / "model.safetensors"
        yolox_file = self.weights_path / "dwpose" / "yolox_l.onnx"
        dwpose_file = self.weights_path / "dwpose" / "dw-ll_ucoco_384.onnx"

        self.weights_present = model_file.is_file()
        self.dwpose_present = yolox_file.is_file() and dwpose_file.is_file()
        return {
            "weights_present": self.weights_present,
            "dwpose_present": self.dwpose_present,
        }

    def load_at_startup(self) -> None:
        """Initialize the configured AI provider once during FastAPI lifespan startup."""
        with self._lock:
            settings = get_settings()
            self.provider = settings.ai_provider
            self.cuda_available = torch.cuda.is_available()
            self.check_weight_files()

            if self.provider == "huggingface":
                self._setup_huggingface_provider(settings)
                return

            if self.loaded and self.pipeline is not None:
                return

            self.space_id = None
            if not self.weights_present or not self.dwpose_present:
                self.loaded = False
                self.error = (
                    f"Required model files missing under '{self.weights_path}'. "
                    "Expected model.safetensors and dwpose/{yolox_l.onnx, dw-ll_ucoco_384.onnx}."
                )
                self.availability_message = (
                    "FASHN VTON v1.5 weights were not found. Store browsing and non-AI features remain active."
                )
                logger.warning(self.error)
                return

            requested_device = settings.MODEL_DEVICE.strip().lower()
            if requested_device.startswith("cuda") and not self.cuda_available:
                self.loaded = False
                self.device = "cpu"
                self.dtype = "float32"
                self.error = (
                    "CUDA GPU is not available in this Python/PyTorch environment "
                    f"(torch={torch.__version__}, cuda_available=False)."
                )
                self.availability_message = (
                    "CUDA GPU unavailable. FASHN VTON v1.5 requires a CUDA-capable GPU (~11 GB VRAM) "
                    "for local virtual try-on, or set AI_PROVIDER=huggingface for remote ZeroGPU inference."
                )
                logger.warning(self.availability_message)
                return

            target_device = requested_device if (requested_device == "cpu" or self.cuda_available) else "cuda"
            try:
                from fashn_vton import TryOnPipeline

                logger.info("Loading FASHN VTON v1.5 pipeline from %s on device=%s", self.weights_path, target_device)
                os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
                self.pipeline = TryOnPipeline(
                    weights_dir=str(self.weights_path),
                    device=target_device,
                )
                self.device = str(self.pipeline.device)
                self.dtype = str(self.pipeline.inference_dtype).replace("torch.", "")
                self.human_parser_ready = getattr(self.pipeline, "hp_model", None) is not None
                self.loaded = True
                self.error = None
                self.availability_message = (
                    f"Local FASHN VTON v1.5 ready on {self.device} ({self.dtype})."
                )
                logger.info(self.availability_message)
            except OSError as exc:
                self.pipeline = None
                self.loaded = False
                self.error = str(exc)
                if getattr(exc, "winerror", None) == 1455 or "paging file" in str(exc).lower():
                    self.availability_message = (
                        "Insufficient Windows virtual memory / paging file to load FASHN VTON v1.5 in CPU float32 mode "
                        "(~8-11 GB RAM/pagefile required). Run on an NVIDIA CUDA GPU (~11+ GB VRAM) or set AI_PROVIDER=huggingface."
                    )
                else:
                    self.availability_message = f"Failed to initialize FASHN VTON v1.5 pipeline: {exc}"
                logger.exception("Failed to load FASHN VTON v1.5 pipeline (OSError)")
            except Exception as exc:
                self.pipeline = None
                self.loaded = False
                self.error = str(exc)
                self.availability_message = f"Failed to initialize FASHN VTON v1.5 pipeline: {exc}"
                logger.exception("Failed to load FASHN VTON v1.5 pipeline")

    def _setup_huggingface_provider(self, settings: Any) -> None:
        """Configure remote Hugging Face ZeroGPU inference without requiring local CUDA."""
        self.pipeline = None
        self.space_id = (settings.HF_SPACE_ID or "fashn-ai/fashn-vton-1.5").strip()
        raw_token = (settings.HF_TOKEN or "").strip().strip('"').strip("'").strip()
        self.hf_token_configured = bool(raw_token)
        try:
            from fashn_human_parser import FashnHumanParser  # noqa: F401
            from .remote_tryon import check_gradio_client_compatibility

            compat = check_gradio_client_compatibility()
            self.gradio_client_version = compat["version"]
            if not compat["token_param"]:
                raise RuntimeError(
                    f"Installed gradio_client ({compat['version']}) does not expose token/hf_token parameters."
                )

            self.device = "huggingface-zerogpu"
            self.dtype = "remote"
            self.human_parser_ready = True
            self.loaded = True
            self.error = None
            token_note = (
                "authenticated HF_TOKEN configured"
                if self.hf_token_configured
                else "public quota mode (set HF_TOKEN in backend/.env for authenticated quota)"
            )
            self.availability_message = (
                f"Cloud ZeroGPU ready via Hugging Face Space '{self.space_id}' "
                f"(gradio_client {self.gradio_client_version}, {token_note})."
            )
            logger.info(self.availability_message)
        except Exception as exc:
            self.loaded = False
            self.error = str(exc)
            self.availability_message = f"Failed to initialize Hugging Face provider: {exc}"
            logger.exception("Failed to initialize Hugging Face provider")

    def unload(self) -> None:
        with self._lock:
            self.pipeline = None
            self.loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def get_gpu_memory_stats(self) -> Dict[str, Optional[Any]]:
        if not torch.cuda.is_available():
            return {
                "gpu_name": None,
                "gpu_memory_allocated_mb": None,
                "gpu_memory_reserved_mb": None,
                "gpu_memory_total_mb": None,
            }
        try:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            return {
                "gpu_name": props.name,
                "gpu_memory_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 2),
                "gpu_memory_reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 2),
                "gpu_memory_total_mb": round(props.total_memory / (1024 * 1024), 2),
            }
        except Exception:
            return {
                "gpu_name": None,
                "gpu_memory_allocated_mb": None,
                "gpu_memory_reserved_mb": None,
                "gpu_memory_total_mb": None,
            }

    def get_status(self, queue_size: int = 0, active_jobs: int = 0) -> Dict[str, Any]:
        settings = get_settings()
        self.provider = settings.ai_provider
        self.hf_token_configured = bool((settings.HF_TOKEN or "").strip().strip('"').strip("'"))
        self.cuda_available = torch.cuda.is_available()
        self.check_weight_files()
        gpu_stats = self.get_gpu_memory_stats()
        return {
            "loaded": self.loaded,
            "provider": self.provider,
            "space_id": self.space_id if self.provider == "huggingface" else None,
            "hf_token_configured": self.hf_token_configured,
            "gradio_client_version": self.gradio_client_version,
            "cuda_available": self.cuda_available,
            "device": self.device,
            "dtype": self.dtype,
            "weights_path": str(self.weights_path),
            "weights_present": self.weights_present,
            "dwpose_present": self.dwpose_present,
            "human_parser_ready": self.human_parser_ready,
            **gpu_stats,
            "queue_size": queue_size,
            "active_jobs": active_jobs,
            "availability_message": self.availability_message,
            "error": self.error,
        }


model_manager = ModelManager()
