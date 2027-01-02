"""Lazy CPU-only lifecycle loader for best.pt classifier + FASHN VTON v1.5 generator."""

import ctypes
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.config import get_settings
from app.core.database import db_manager
from .best_pt_model import BestPtModelService

logger = logging.getLogger("app.ai.model_loader")


def get_system_memory_info() -> Dict[str, float]:
    """Return physical RAM and Windows commit memory availability in GB."""
    vm = psutil.virtual_memory()
    info: Dict[str, float] = {
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "ram_used_percent": round(float(vm.percent), 1),
    }
    if os.name == "nt":
        try:
            buf = (ctypes.c_ulong * 16)()
            buf[0] = 64
            ctypes.windll.kernel32.GlobalMemoryStatusEx(buf)
            vals = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ulonglong))
            info["total_commit_gb"] = round(vals[3] / (1024**3), 2)
            info["available_commit_gb"] = round(vals[4] / (1024**3), 2)
        except Exception:
            pass
    return info


def _wrap_bf16_modules_for_fp32_cpu(model: nn.Module) -> None:
    """
    Keep model weights stored in memory-mapped BF16 (~1.85 GB) while computing
    per-layer Linear / Conv2d / RMSNorm operations in FP32 on CPU to avoid
    both Windows commit OOM (~5.6 GB) and slow emulated BF16 CPU matmuls.
    """
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            def _linear_fwd(x: torch.Tensor, m_ref: nn.Linear = mod) -> torch.Tensor:
                b = m_ref.bias.float() if m_ref.bias is not None else None
                return F.linear(x.float(), m_ref.weight.float(), b)

            mod.forward = _linear_fwd  # type: ignore[method-assign]
        elif isinstance(mod, nn.Conv2d):
            def _conv_fwd(x: torch.Tensor, m_ref: nn.Conv2d = mod) -> torch.Tensor:
                b = m_ref.bias.float() if m_ref.bias is not None else None
                return F.conv2d(
                    x.float(),
                    m_ref.weight.float(),
                    b,
                    m_ref.stride,
                    m_ref.padding,
                    m_ref.dilation,
                    m_ref.groups,
                )

            mod.forward = _conv_fwd  # type: ignore[method-assign]
        elif type(mod).__name__ == "RMSNorm" and hasattr(mod, "scale"):
            def _rmsnorm_fwd(x: torch.Tensor, m_ref: Any = mod) -> torch.Tensor:
                xf = x.float()
                rrms = torch.rsqrt(torch.mean(xf**2, dim=-1, keepdim=True) + 1e-6)
                return (xf * rrms) * m_ref.scale.float()

            mod.forward = _rmsnorm_fwd  # type: ignore[method-assign]


class TryOnCancelledError(RuntimeError):
    """Raised when an active try-on inference job is cancelled by the user."""


def _build_cpu_safe_tryon_pipeline(weights_dir: Path) -> Any:
    """Instantiate official TryOnPipeline forced on CPU with low-RAM load + real step callbacks."""
    from fashn_vton import TryOnPipeline
    from fashn_vton.tryon_mmdit import TryOnModel
    from fashn_vton.utils import get_rf_schedule, load_checkpoint, tensor_to_pil

    class CpuSafeTryOnPipeline(TryOnPipeline):
        _step_callback: Optional[Callable[[int, int, float], None]] = None
        _cancel_check: Optional[Callable[[], bool]] = None

        def _setup_tryon_model(self):
            model_path = os.path.join(self.weights_dir, "model.safetensors")
            self.logger.info("Loading TryOnModel on CPU (meta+assign BF16 storage, FP32 compute) from %s", model_path)
            with torch.device("meta"):
                self.tryon_model = TryOnModel()
            state_dict = load_checkpoint(model_path, device="cpu")
            self.tryon_model.load_state_dict(state_dict, assign=True)
            _wrap_bf16_modules_for_fp32_cpu(self.tryon_model)
            self.tryon_model.eval()
            self.inference_dtype = torch.float32
            self.logger.info("TryOnModel ready on CPU (FP32 compute)")

        @torch.inference_mode()
        def _sample(
            self,
            *,
            ca_images: torch.Tensor,
            garment_images: torch.Tensor,
            person_poses: torch.Tensor,
            garment_poses: torch.Tensor,
            garment_categories: torch.Tensor,
            num_timesteps: int = 30,
            time_shift_mu: float = 1.5,
            guidance_scale: float = 1.5,
            skip_cfg_last_n_steps: int = 1,
            use_tqdm: bool = True,
        ) -> List[Any]:
            device, dtype = ca_images.device, ca_images.dtype
            batch_size = ca_images.shape[0]
            c, h, w = self.tryon_model.channels_in, *self.tryon_model.input_shape
            images = torch.randn((batch_size, c, h, w), dtype=dtype, device=device)
            timesteps = get_rf_schedule(num_steps=num_timesteps, mu=time_shift_mu)
            model_kwargs = {
                "person_poses": person_poses,
                "garment_poses": garment_poses,
                "ca_images": ca_images,
                "garment_images": garment_images,
                "garment_categories": garment_categories,
            }

            for step_idx, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):
                if self._cancel_check is not None and self._cancel_check():
                    raise TryOnCancelledError("Try-on generation cancelled by user.")

                step_t0 = time.perf_counter()
                dt = t_prev - t_curr
                t_vec = torch.full((batch_size,), t_curr, dtype=dtype, device=device)
                pred = self.tryon_model.forward_for_cfg(images, t_vec, **model_kwargs)
                v_c, v_u = pred["v_c"], pred["v_u"]

                if skip_cfg_last_n_steps > 0 and step_idx >= num_timesteps - skip_cfg_last_n_steps:
                    v_guided = v_c
                else:
                    v_guided = v_u + guidance_scale * (v_c - v_u)

                images = images + dt * v_guided
                step_dur = round(time.perf_counter() - step_t0, 2)
                self.logger.info("FASHN-VTON CPU diffusion step %d/%d finished in %.2fs", step_idx + 1, num_timesteps, step_dur)
                if self._step_callback is not None:
                    self._step_callback(step_idx + 1, num_timesteps, step_dur)

            images = images.to(dtype=torch.float).clamp_(-1.0, 1.0)
            return [tensor_to_pil(img, unnormalize=True) for img in images]

    return CpuSafeTryOnPipeline(weights_dir=str(weights_dir), device="cpu")


class ModelManager:
    """
    Coordinates lazy CPU loading and reuse of:
      1. backend/fashn-vton-1.5/best.pt (EfficientNet-B2 garment classifier)
      2. backend/fashn-vton-1.5/weights/model.safetensors (FASHN VTON v1.5 generator)
    GPU/CUDA and external remote inference are disabled.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pipeline: Optional[Any] = None
        self.best_pt_service: BestPtModelService = BestPtModelService()
        self.provider: str = "local"
        self.space_id: Optional[str] = None
        self.loaded: bool = False
        self.models_initialized: bool = False
        self.cuda_available: bool = False
        self.device: str = "cpu"
        self.dtype: str = "float32"
        self.best_model_path: Path = get_settings().resolved_best_model_path
        self.weights_path: Path = get_settings().resolved_model_weights_path
        self.weights_present: bool = False
        self.dwpose_present: bool = False
        self.classifier_present: bool = False
        self.human_parser_ready: bool = False
        self.hf_token_configured: bool = False
        self.gradio_client_version: Optional[str] = None
        self.supports_generation: bool = False
        self.model_architecture: Optional[str] = None
        self.model_classes: List[str] = ["tops", "bottoms", "one-pieces"]
        self.error: Optional[str] = None
        self.availability_message: str = "Model has not been initialized yet."

    def check_weight_files(self) -> Dict[str, bool]:
        settings = get_settings()
        self.best_model_path = settings.resolved_best_model_path
        self.weights_path = settings.resolved_model_weights_path

        self.classifier_present = self.best_model_path.is_file()
        model_file = self.weights_path / "model.safetensors"
        yolox_file = self.weights_path / "dwpose" / "yolox_l.onnx"
        dwpose_file = self.weights_path / "dwpose" / "dw-ll_ucoco_384.onnx"

        self.weights_present = model_file.is_file()
        self.dwpose_present = yolox_file.is_file() and dwpose_file.is_file()
        return {
            "classifier_present": self.classifier_present,
            "weights_present": self.weights_present,
            "dwpose_present": self.dwpose_present,
        }

    def load_at_startup(self) -> None:
        """
        Configure active provider at FastAPI startup without running heavy inference on this laptop.
        When AI_PROVIDER=modal, inference runs remotely on Modal T4 GPU containers.
        """
        with self._lock:
            settings = get_settings()
            self.provider = settings.ai_provider
            self.space_id = None
            self.cuda_available = False

            if self.provider == "modal":
                self.pipeline = None
                self.models_initialized = False
                self.device = "modal-t4"
                self.dtype = "remote-cuda"
                self.check_weight_files()
                modal_url = bool((settings.MODAL_TRYON_URL or "").strip())
                modal_tok = bool((settings.MODAL_API_TOKEN or "").strip())
                self.loaded = modal_url and modal_tok
                self.supports_generation = self.loaded
                self.model_architecture = "Modal T4 GPU (FASHN-VTON 1.5 + optional best.pt)"
                self.model_classes = ["tops", "bottoms", "one-pieces"]
                if self.loaded:
                    self.error = None
                    self.availability_message = (
                        "Remote Modal T4 GPU service configured (scales to zero when idle; laptop inference disabled)."
                    )
                else:
                    self.error = "MODAL_TRYON_URL or MODAL_API_TOKEN is missing in backend/.env."
                    self.availability_message = (
                        "Modal GPU service is not configured yet. Deploy modal_service/vton_app.py and set "
                        "MODAL_TRYON_URL and MODAL_API_TOKEN in backend/.env."
                    )
                logger.info(self.availability_message)
                return

            self.device = "cpu"
            self.dtype = "float32"
            self.check_weight_files()

            missing: List[str] = []
            if not self.classifier_present:
                missing.append(str(self.best_model_path))
            if not self.weights_present:
                missing.append(str(self.weights_path / "model.safetensors"))
            if not self.dwpose_present:
                missing.append(str(self.weights_path / "dwpose"))

            if missing:
                self.loaded = False
                self.supports_generation = False
                self.error = f"Required local model files missing: {', '.join(missing)}"
                self.availability_message = (
                    "Required local CPU model files are missing. Check backend/fashn-vton-1.5/best.pt and weights/."
                )
                logger.warning(self.error)
                return

            mem = get_system_memory_info()
            self.loaded = True
            self.supports_generation = True
            self.model_architecture = "best.pt (EfficientNet-B2 classifier) + FASHN-VTON 1.5 (CPU)"
            self.model_classes = ["tops", "bottoms", "one-pieces"]
            self.error = None
            self.availability_message = (
                f"Local CPU ready (lazy load on first generation; RAM free {mem['available_ram_gb']}/{mem['total_ram_gb']} GB)."
            )
            logger.info(self.availability_message)

    def ensure_loaded(self) -> None:
        """Load best.pt + FASHN VTON v1.5 once on CPU when first inference runs, then reuse."""
        if self.models_initialized and self.pipeline is not None and self.best_pt_service.model is not None:
            return

        with self._lock:
            if self.models_initialized and self.pipeline is not None and self.best_pt_service.model is not None:
                return

            self.check_weight_files()
            if not (self.classifier_present and self.weights_present and self.dwpose_present):
                raise RuntimeError(
                    "Local CPU models missing. Ensure best.pt, model.safetensors, and dwpose ONNX files exist."
                )

            settings = get_settings()
            mem = get_system_memory_info()
            if mem["available_ram_gb"] < settings.MIN_REQUIRED_FREE_RAM_GB:
                avail_commit = mem.get("available_commit_gb", mem["available_ram_gb"])
                if avail_commit < 2.2:
                    raise MemoryError(
                        f"Insufficient system memory to load FASHN-VTON 1.5 on CPU "
                        f"(free RAM: {mem['available_ram_gb']} GB of {mem['total_ram_gb']} GB, "
                        f"free commit: {avail_commit} GB). Close memory-heavy applications and retry."
                    )

            try:
                os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
                logger.info("Lazy-loading best.pt classifier on CPU from %s", self.best_model_path)
                self.best_pt_service.load(self.best_model_path)

                logger.info("Lazy-loading FASHN VTON v1.5 generator on CPU from %s", self.weights_path)
                self.pipeline = _build_cpu_safe_tryon_pipeline(self.weights_path)
                self.human_parser_ready = getattr(self.pipeline, "hp_model", None) is not None
                self.models_initialized = True
                self.loaded = True
                self.supports_generation = True
                self.error = None
                self.availability_message = "Local CPU pipeline loaded (best.pt + FASHN VTON v1.5)."
                logger.info(self.availability_message)
            except (MemoryError, OSError) as exc:
                self.pipeline = None
                self.models_initialized = False
                self.error = str(exc)
                if getattr(exc, "winerror", None) == 1455 or "paging file" in str(exc).lower() or isinstance(exc, MemoryError):
                    raise MemoryError(
                        f"Hardware memory limit reached while loading FASHN-VTON 1.5 on CPU "
                        f"(system RAM: {mem['available_ram_gb']}/{mem['total_ram_gb']} GB free): {exc}"
                    ) from exc
                raise

    def unload(self) -> None:
        with self._lock:
            self.pipeline = None
            self.best_pt_service.unload()
            self.models_initialized = False
            self.loaded = False

    def get_status(self, queue_size: int = 0, active_jobs: int = 0) -> Dict[str, Any]:
        settings = get_settings()
        self.provider = settings.ai_provider
        self.check_weight_files()
        mem = get_system_memory_info()
        if self.provider == "modal":
            modal_url = bool((settings.MODAL_TRYON_URL or "").strip())
            modal_tok = bool((settings.MODAL_API_TOKEN or "").strip())
            budget_usd = round(max(0.0, float(settings.MODAL_MONTHLY_BUDGET_USD)), 2)
            spend_usd = 0.0
            quota_exhausted = False
            if db_manager.connected and db_manager.db is not None:
                month_key = datetime.now(timezone.utc).strftime("%Y-%m")
                usage_doc = db_manager.db["ai_usage_monthly"].find_one({"month": month_key})
                if usage_doc:
                    spend_usd = round(float(usage_doc.get("estimated_spend_usd") or 0.0), 4)
                    quota_exhausted = bool(usage_doc.get("quota_exhausted", False)) or spend_usd >= budget_usd

            is_configured = modal_url and modal_tok
            is_ready = is_configured and not quota_exhausted
            remaining_usd = round(max(0.0, budget_usd - spend_usd), 4)
            self.loaded = is_ready
            self.supports_generation = is_ready
            return {
                "loaded": is_ready,
                "provider": "modal",
                "space_id": "modal-t4",
                "hf_token_configured": modal_tok,
                "gradio_client_version": None,
                "cuda_available": False,
                "device": "modal-t4",
                "dtype": "remote-cuda",
                "weights_path": str(self.weights_path),
                "weights_present": self.weights_present,
                "dwpose_present": self.dwpose_present,
                "human_parser_ready": True,
                "supports_generation": is_ready,
                "model_architecture": self.model_architecture or "Modal T4 GPU (FASHN-VTON 1.5 + best.pt)",
                "model_classes": list(self.model_classes),
                "gpu_name": "Modal NVIDIA T4 (scale-to-zero)",
                "gpu_memory_allocated_mb": None,
                "gpu_memory_reserved_mb": None,
                "gpu_memory_total_mb": 16384.0,
                "queue_size": queue_size,
                "active_jobs": active_jobs,
                "quota_exhausted": quota_exhausted,
                "monthly_budget_usd": budget_usd,
                "monthly_spend_usd": spend_usd,
                "remaining_budget_usd": remaining_usd,
                "availability_message": (
                    "Monthly AI quota exhausted"
                    if quota_exhausted
                    else (
                        "Remote Modal T4 GPU service configured (scales to zero after 10s idle; $25/mo budget cap)."
                        if is_configured
                        else "Modal GPU service is not configured yet. Set MODAL_TRYON_URL and MODAL_API_TOKEN in backend/.env."
                    )
                ),
                "error": (
                    "Monthly AI quota exhausted"
                    if quota_exhausted
                    else (None if is_configured else "MODAL_TRYON_URL or MODAL_API_TOKEN missing in backend/.env.")
                ),
            }
        return {
            "loaded": self.loaded,
            "provider": "local",
            "space_id": None,
            "hf_token_configured": False,
            "gradio_client_version": None,
            "cuda_available": False,
            "device": "cpu",
            "dtype": self.dtype,
            "weights_path": str(self.weights_path),
            "weights_present": self.weights_present,
            "dwpose_present": self.dwpose_present,
            "human_parser_ready": self.human_parser_ready or (self.weights_present and self.dwpose_present),
            "supports_generation": self.supports_generation,
            "model_architecture": self.model_architecture,
            "model_classes": list(self.model_classes),
            "gpu_name": f"CPU ({os.cpu_count() or '?'} threads · {mem['available_ram_gb']}/{mem['total_ram_gb']} GB RAM free)",
            "gpu_memory_allocated_mb": None,
            "gpu_memory_reserved_mb": None,
            "gpu_memory_total_mb": round(mem["total_ram_gb"] * 1024.0, 1),
            "queue_size": queue_size,
            "active_jobs": active_jobs,
            "availability_message": self.availability_message,
            "error": self.error,
        }


model_manager = ModelManager()
