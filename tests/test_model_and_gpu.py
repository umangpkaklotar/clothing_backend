"""Tests for Modal T4 GPU provider routing, secret protection, and remote error handling (no local inference)."""

import ast
from datetime import datetime, timezone
import io
from pathlib import Path
import sys

from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai.modal_tryon import ModalTryOnClient, ModalTryOnError
from app.ai.model_loader import ModelManager
from app.core.config import get_settings


def test_modal_provider_status_never_loads_local_weights_or_leaks_secret():
    settings = get_settings()
    orig_provider = settings.AI_PROVIDER
    orig_url = settings.MODAL_TRYON_URL
    orig_tok = settings.MODAL_API_TOKEN

    try:
        settings.AI_PROVIDER = "modal"
        settings.MODAL_TRYON_URL = "https://example-modal-app.modal.run"
        settings.MODAL_API_TOKEN = "modal_secret_do_not_expose_98765"

        mgr = ModelManager()
        mgr.load_at_startup()
        st = mgr.get_status()

        assert st["loaded"] is True
        assert st["provider"] == "modal"
        assert st["device"] == "modal-t4"
        assert st["cuda_available"] is False
        assert mgr.models_initialized is False
        assert mgr.pipeline is None
        assert "modal_secret_do_not_expose_98765" not in str(st)
    finally:
        settings.AI_PROVIDER = orig_provider
        settings.MODAL_TRYON_URL = orig_url
        settings.MODAL_API_TOKEN = orig_tok


def test_modal_tryon_client_request_and_error_handling(monkeypatch):
    settings = get_settings()
    orig_url = settings.MODAL_TRYON_URL
    orig_tok = settings.MODAL_API_TOKEN

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 140, 160)).save(buf, format="PNG")
    fake_png = buf.getvalue()
    captured = {}

    class FakeResp:
        def __init__(self, status_code: int, content: bytes = b"", text: str = "", headers=None) -> None:
            self.status_code = status_code
            self.content = content
            self.text = text
            self.headers = headers or {}

    class FakeHttpxClient:
        def __init__(self, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, files=None, data=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["data"] = data
            captured["calls"] = captured.get("calls", 0) + 1
            mode = captured.get("mode", "ok")
            if mode == "auth":
                return FakeResp(401, text="Unauthorized")
            if mode == "rate":
                return FakeResp(429, text="Too many requests")
            if mode == "quota":
                return FakeResp(402, text="Workspace spend limit reached")
            return FakeResp(
                200,
                content=fake_png,
                headers={"X-Detected-Category": "tops", "X-GPU-Duration-Seconds": "14.2"},
            )

    monkeypatch.setattr("app.ai.modal_tryon.httpx.Client", FakeHttpxClient)

    try:
        settings.MODAL_TRYON_URL = "https://workspace--vton.modal.run"
        settings.MODAL_API_TOKEN = "modal_secret_token_abc"

        client = ModalTryOnClient()
        person = Image.new("RGB", (64, 64), (200, 180, 170))
        garment = Image.new("RGB", (64, 64), (20, 30, 40))

        img, det_cat, gpu_dur = client.predict(
            person_image=person,
            garment_image=garment,
            category="auto",
            garment_photo_type="flat-lay",
            num_timesteps=20,
            seed=42,
        )
        assert captured["url"] == "https://workspace--vton.modal.run/try-on"
        assert captured["headers"]["Authorization"] == "Bearer modal_secret_token_abc"
        assert captured["data"]["category"] == "auto"
        assert img.size == (64, 64)
        assert det_cat == "tops"
        assert gpu_dur == 14.2

        captured["mode"] = "auth"
        with pytest.raises(ModalTryOnError) as exc_auth:
            client.predict(person_image=person, garment_image=garment)
        assert exc_auth.value.code == "auth_error"

        captured["mode"] = "rate"
        with pytest.raises(ModalTryOnError) as exc_rate:
            client.predict(person_image=person, garment_image=garment)
        assert exc_rate.value.code == "rate_limit"

        calls_before_quota = captured["calls"]
        captured["mode"] = "quota"
        with pytest.raises(ModalTryOnError) as exc_quota:
            client.predict(person_image=person, garment_image=garment)
        assert exc_quota.value.code == "quota_exhausted"
        assert str(exc_quota.value) == "Monthly AI quota exhausted"
        # Single attempt only (no automatic retries on quota/billing error)
        assert captured["calls"] == calls_before_quota + 1
    finally:
        settings.MODAL_TRYON_URL = orig_url
        settings.MODAL_API_TOKEN = orig_tok


def test_modal_autoscaling_and_health_independence():
    vton_src = (BACKEND_DIR / "modal_service" / "vton_app.py").read_text(encoding="utf-8")
    tree = ast.parse(vton_src)

    cls_kwargs = {}
    fn_kwargs = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "FashnVtonGpuWorker":
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and dec.keywords:
                    cls_kwargs.update({kw.arg: ast.literal_eval(kw.value) for kw in dec.keywords if isinstance(kw.value, ast.Constant)})
        if isinstance(node, ast.FunctionDef) and node.name == "web_app":
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and dec.keywords:
                    fn_kwargs.update({kw.arg: ast.literal_eval(kw.value) for kw in dec.keywords if isinstance(kw.value, ast.Constant)})

    assert cls_kwargs == {
        "gpu": "T4",
        "min_containers": 0,
        "max_containers": 1,
        "buffer_containers": 0,
        "scaledown_window": 10,
        "retries": 0,
        "timeout": 600,
    }
    assert fn_kwargs == {
        "min_containers": 0,
        "max_containers": 1,
        "buffer_containers": 0,
        "scaledown_window": 10,
        "retries": 0,
        "timeout": 600,
    }
    # Ensure /health route inside ASGI gateway does not reference FashnVtonGpuWorker
    health_segment = vton_src.split('@api.get("/health")', 1)[1].split('@api.post("/try-on")', 1)[0]
    assert "FashnVtonGpuWorker" not in health_segment
