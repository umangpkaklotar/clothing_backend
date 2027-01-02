"""
Separate Modal GPU inference service for FASHN VTON v1.5 + optional best.pt classifier.

Architecture:
  - Lightweight CPU ASGI gateway (@modal.asgi_app): verifies Bearer token via
    constant-time comparison, enforces 10 MB upload limit, and avoids waking GPU
    containers on unauthorized requests.
  - T4 GPU worker (FashnVtonGpuWorker): mounts Modal Volume `fashn-vton-weights`,
    loads FASHN VTON v1.5 + optional best.pt once per warm container, and scales
    strictly to zero when idle (`min_containers=0`, `scaledown_window=60`).
"""

import io
import os
from pathlib import Path
import secrets
import time
from typing import Literal

import modal

APP_NAME = "fashn-vton-gpu-service"
VOLUME_NAME = "fashn-vton-weights"
SECRET_NAME = "vton-api-secret"
MODEL_MOUNT_DIR = "/models"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

app = modal.App(APP_NAME)
weights_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
api_secret = modal.Secret.from_name(SECRET_NAME)

LOCAL_FASHN_DIR = Path(__file__).resolve().parent.parent / "fashn-vton-1.5"

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "onnxruntime-gpu>=1.18.0",
        "fashn-human-parser>=0.1.1",
        "safetensors>=0.4.0",
        "huggingface_hub>=0.20.0",
        "einops>=0.7.0",
        "tqdm>=4.65.0",
        "opencv-python-headless>=4.8.0",
        "pillow>=10.0.0",
        "numpy>=1.26.0",
    )
    .add_local_dir(str(LOCAL_FASHN_DIR / "src"), remote_path="/opt/fashn_pkg/src", copy=True)
    .add_local_file(str(LOCAL_FASHN_DIR / "pyproject.toml"), remote_path="/opt/fashn_pkg/pyproject.toml", copy=True)
    .add_local_file(str(LOCAL_FASHN_DIR / "README.md"), remote_path="/opt/fashn_pkg/README.md", copy=True)
    .run_commands("pip install --no-deps /opt/fashn_pkg")
)

gateway_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "fastapi[standard]>=0.115.0",
    "python-multipart>=0.0.9",
)


@app.cls(
    image=gpu_image,
    gpu="T4",
    volumes={MODEL_MOUNT_DIR: weights_volume},
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=10,
    retries=0,
    timeout=600,
)
class FashnVtonGpuWorker:
    """Warm NVIDIA T4 container holding FASHN VTON v1.5 and optional best.pt classifier."""

    @modal.enter()
    def load_models(self) -> None:
        from fashn_vton import TryOnPipeline
        import torch
        from torchvision import models, transforms

        os.environ["HF_HOME"] = f"{MODEL_MOUNT_DIR}/hf_cache"
        weights_dir = Path(MODEL_MOUNT_DIR) / "weights"
        if not (weights_dir / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"Missing {weights_dir / 'model.safetensors'} in Modal Volume '{VOLUME_NAME}'."
            )

        self.pipeline = TryOnPipeline(weights_dir=str(weights_dir), device="cuda")

        self.classifier = None
        self.classifier_classes = ["tops", "bottoms", "one-pieces"]
        self.classifier_tf = transforms.Compose(
            [
                transforms.Resize(304, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(288),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        best_pt_path = Path(MODEL_MOUNT_DIR) / "best.pt"
        if best_pt_path.is_file():
            ckpt = torch.load(best_pt_path, map_location="cpu", weights_only=True)
            classes = [str(c) for c in (ckpt.get("classes") or self.classifier_classes)]
            net = models.efficientnet_b2(weights=None, num_classes=len(classes))
            net.load_state_dict(ckpt["model"], strict=True)
            net.to("cuda" if torch.cuda.is_available() else "cpu").eval()
            self.classifier = net
            self.classifier_classes = classes

        # Persist human parser cache inside Volume after first container init
        weights_volume.commit()

    def _classify_garment(self, garment_rgb) -> Literal["tops", "bottoms", "one-pieces"]:
        import torch

        if self.classifier is None:
            return "tops"
        device = next(self.classifier.parameters()).device
        x = self.classifier_tf(garment_rgb).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = self.classifier(x)
            idx = int(torch.argmax(logits, dim=-1).item())
        detected = self.classifier_classes[idx] if idx < len(self.classifier_classes) else "tops"
        return detected if detected in ("tops", "bottoms", "one-pieces") else "tops"  # type: ignore[return-value]

    @modal.method()
    def infer_bytes(
        self,
        person_bytes: bytes,
        garment_bytes: bytes,
        category: str = "auto",
        photo_type: str = "flat-lay",
        num_timesteps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 42,
    ) -> tuple[bytes, str, float]:
        from PIL import Image
        import torch

        started = time.perf_counter()
        person_rgb = Image.open(io.BytesIO(person_bytes)).convert("RGB")
        garment_rgb = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

        cat = (category or "auto").strip().lower()
        if cat == "auto":
            resolved_cat = self._classify_garment(garment_rgb)
        elif cat in ("tops", "bottoms", "one-pieces"):
            resolved_cat = cat
        else:
            resolved_cat = "tops"

        g_type = "model" if (photo_type or "").strip().lower() == "model" else "flat-lay"
        steps = max(10, min(int(num_timesteps), 50))

        with torch.inference_mode():
            result = self.pipeline(
                person_image=person_rgb,
                garment_image=garment_rgb,
                category=resolved_cat,
                garment_photo_type=g_type,
                num_samples=1,
                num_timesteps=steps,
                guidance_scale=float(guidance_scale),
                seed=int(seed),
                segmentation_free=True,
            )

        out_img = result.images[0].convert("RGB")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        elapsed = round(time.perf_counter() - started, 2)
        return buf.getvalue(), resolved_cat, elapsed


@app.function(
    image=gateway_image,
    secrets=[api_secret],
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=10,
    retries=0,
    timeout=600,
)
@modal.asgi_app()
def web_app():
    from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile

    api = FastAPI(title="FASHN VTON v1.5 Modal GPU Gateway")

    def _verify_auth(authorization: str | None) -> None:
        expected = os.environ.get("MODAL_API_TOKEN", "").strip()
        if not expected:
            raise HTTPException(status_code=500, detail="Server token not configured.")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token.")
        provided = authorization[7:].strip()
        if not secrets.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Invalid secret token.")

    @api.get("/health")
    async def health():
        return {"status": "ok", "service": APP_NAME, "gpu": "T4"}

    @api.post("/try-on")
    async def try_on(
        person: UploadFile = File(...),
        garment: UploadFile = File(...),
        category: str = Form("auto"),
        photo_type: str = Form("flat-lay"),
        num_timesteps: int = Form(20),
        guidance_scale: float = Form(1.5),
        seed: int = Form(42),
        authorization: str | None = Header(default=None),
    ):
        _verify_auth(authorization)

        person_bytes = await person.read()
        garment_bytes = await garment.read()
        if not person_bytes or not garment_bytes:
            raise HTTPException(status_code=400, detail="Both person and garment images are required.")
        if len(person_bytes) > MAX_UPLOAD_BYTES or len(garment_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Each image must be 10 MB or smaller.")

        png_bytes, detected_cat, elapsed = FashnVtonGpuWorker().infer_bytes.remote(
            person_bytes=person_bytes,
            garment_bytes=garment_bytes,
            category=category,
            photo_type=photo_type,
            num_timesteps=num_timesteps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Detected-Category": detected_cat,
                "X-GPU-Duration-Seconds": str(elapsed),
                "Cache-Control": "no-store",
            },
        )

    return api
