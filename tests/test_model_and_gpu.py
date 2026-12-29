"""Tests for dual AI providers (local CUDA + Hugging Face ZeroGPU), weights, and error handling."""

import inspect
from pathlib import Path
import sys
import types

from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import torch

from app.ai.model_loader import ModelManager
from app.ai.remote_tryon import (
    RemoteTryOnClient,
    RemoteTryOnError,
    check_gradio_client_compatibility,
)
from app.core.config import get_settings


def test_model_files_available():
    settings = get_settings()
    weights_dir = settings.resolved_model_weights_path
    assert weights_dir.exists(), f"Resolved weights dir missing: {weights_dir}"
    assert (weights_dir / "model.safetensors").is_file()
    assert (weights_dir / "dwpose" / "yolox_l.onnx").is_file()
    assert (weights_dir / "dwpose" / "dw-ll_ucoco_384.onnx").is_file()


def test_official_fashn_vton_pipeline_signature():
    from fashn_vton import TryOnPipeline

    init_sig = inspect.signature(TryOnPipeline.__init__)
    assert "weights_dir" in init_sig.parameters
    assert "device" in init_sig.parameters

    call_sig = inspect.signature(TryOnPipeline.__call__)
    for param in (
        "person_image",
        "garment_image",
        "category",
        "garment_photo_type",
        "num_samples",
        "num_timesteps",
        "guidance_scale",
        "seed",
        "segmentation_free",
    ):
        assert param in call_sig.parameters


def test_gradio_client_compatibility_check():
    compat = check_gradio_client_compatibility()
    assert compat["version"] != "unknown"
    assert compat["token_param"] in ("token", "hf_token")
    assert compat["supports_submit"] is True
    assert compat["supports_predict"] is True
    assert compat["supports_download_files"] is True


def test_dual_provider_status_reporting():
    settings = get_settings()
    orig_provider = settings.AI_PROVIDER
    orig_token = settings.HF_TOKEN

    try:
        # 1. Local CUDA provider behavior when CUDA is absent
        settings.AI_PROVIDER = "local"
        local_mgr = ModelManager()
        status = local_mgr.get_status()
        assert status["weights_present"] is True
        assert status["dwpose_present"] is True
        assert status["cuda_available"] == torch.cuda.is_available()

        if not torch.cuda.is_available():
            local_mgr.load_at_startup()
            after = local_mgr.get_status()
            assert after["loaded"] is False
            assert after["provider"] == "local"
            assert "CUDA" in after["availability_message"]

        # 2. Hugging Face ZeroGPU provider loads cleanly without local CUDA and hides HF_TOKEN
        settings.AI_PROVIDER = "huggingface"
        settings.HF_TOKEN = "hf_secret_unit_test_value_123456"
        hf_mgr = ModelManager()
        hf_mgr.load_at_startup()
        hf_status = hf_mgr.get_status()
        assert hf_status["loaded"] is True
        assert hf_status["provider"] == "huggingface"
        assert hf_status["device"] == "huggingface-zerogpu"
        assert hf_status["space_id"] == settings.HF_SPACE_ID
        assert hf_status["hf_token_configured"] is True
        assert hf_status["gradio_client_version"] is not None
        assert "hf_secret_unit_test_value_123456" not in str(hf_status)
    finally:
        settings.AI_PROVIDER = orig_provider
        settings.HF_TOKEN = orig_token


def test_remote_error_categorization():
    code, quota_msg = RemoteTryOnClient.classify_remote_error(
        RuntimeError("You have exceeded your ZeroGPU runs limit"), "fashn-ai/fashn-vton-1.5"
    )
    assert code == "quota_exhausted"
    assert "quota" in quota_msg.lower()

    code, queue_msg = RemoteTryOnClient.classify_remote_error(
        RuntimeError("Queue is full, please try again later"), "fashn-ai/fashn-vton-1.5"
    )
    assert code == "queue_delay"
    assert "queue" in queue_msg.lower()

    code, auth_msg = RemoteTryOnClient.classify_remote_error(
        RuntimeError("401 Unauthorized"), "fashn-ai/fashn-vton-1.5"
    )
    assert code == "auth_error"
    assert "authentication" in auth_msg.lower()

    code, timeout_msg = RemoteTryOnClient.classify_remote_error(
        TimeoutError("ReadTimeout"), "fashn-ai/fashn-vton-1.5"
    )
    assert code == "timeout"
    assert "timed out" in timeout_msg.lower()

    code, space_msg = RemoteTryOnClient.classify_remote_error(
        RuntimeError("503 Space is currently building"), "fashn-ai/fashn-vton-1.5"
    )
    assert code == "space_unavailable"
    assert "unavailable" in space_msg.lower()


def test_remote_client_auth_no_retry_on_quota_and_temp_cleanup(monkeypatch):
    settings = get_settings()
    orig_token = settings.HF_TOKEN
    client_wrapper = RemoteTryOnClient()
    captured: dict = {"init_calls": 0, "submit_calls": 0, "progress": [], "download_paths": []}

    class FakeStatusEnum:
        def __init__(self, value: str) -> None:
            self.value = value

    class FakeQuotaJob:
        def done(self) -> bool:
            return True

        def status(self):
            return types.SimpleNamespace(code=FakeStatusEnum("FINISHED"), rank=0, queue_size=0, eta=0, progress_data=None)

        def result(self, timeout=None):
            raise RuntimeError("You have exceeded your ZeroGPU runs limit.")

    class FakeSuccessJob:
        def __init__(self, out_dir: str) -> None:
            self._checks = 0
            self._out_dir = out_dir

        def done(self) -> bool:
            self._checks += 1
            return self._checks >= 2

        def status(self):
            return types.SimpleNamespace(
                code=FakeStatusEnum("IN_QUEUE"),
                rank=1,
                queue_size=4,
                eta=18.0,
                progress_data=None,
            )

        def result(self, timeout=None):
            dest = Path(self._out_dir) / "remote_out.png"
            Image.new("RGB", (64, 64), (10, 20, 30)).save(dest, format="PNG")
            captured["download_paths"].append(dest)
            return {"path": str(dest)}

    class FakeClient:
        def __init__(self, src: str, token=None, download_files=None, httpx_kwargs=None, **kwargs) -> None:
            captured["init_calls"] += 1
            captured["src"] = src
            captured["token"] = token
            captured["httpx_kwargs"] = httpx_kwargs
            self.output_dir = download_files

        def submit(self, **kwargs):
            captured["submit_calls"] += 1
            if captured["submit_calls"] == 1:
                return FakeQuotaJob()
            return FakeSuccessJob(self.output_dir)

    monkeypatch.setattr("app.ai.remote_tryon.Client", FakeClient)

    try:
        settings.HF_TOKEN = "hf_test_token_secret_999"
        person = Image.new("RGB", (64, 64), (200, 180, 160))
        garment = Image.new("RGB", (64, 64), (30, 40, 50))

        # 1. Quota exhausted raises RemoteTryOnError immediately with ZERO retries
        with pytest.raises(RemoteTryOnError) as exc_info:
            client_wrapper.predict(
                person_image=person,
                garment_image=garment,
                category="tops",
                garment_photo_type="flat-lay",
            )
        assert exc_info.value.code == "quota_exhausted"
        assert captured["submit_calls"] == 1
        assert captured["token"] == "hf_test_token_secret_999"

        # 2. Successful remote run reports queue progress and cleans up temporary directory
        out = client_wrapper.predict(
            person_image=person,
            garment_image=garment,
            category="tops",
            garment_photo_type="flat-lay",
            progress_callback=lambda msg, pct: captured["progress"].append((msg, pct)),
        )
        assert out.size == (64, 64)
        assert any("queue" in msg.lower() for msg, _ in captured["progress"])
        assert captured["download_paths"] and not captured["download_paths"][0].exists()
    finally:
        settings.HF_TOKEN = orig_token
