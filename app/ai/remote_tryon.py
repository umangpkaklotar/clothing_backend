"""Remote Hugging Face ZeroGPU inference client using gradio_client."""

import inspect
import logging
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from gradio_client import Client, handle_file
import gradio_client
from gradio_client.exceptions import AppError, AuthenticationError
import httpx
from PIL import Image

from app.core.config import get_settings
from app.utils.image_utils import open_validated_image

logger = logging.getLogger("app.ai.remote_tryon")

ProgressCallback = Optional[Callable[[str, Optional[int]], None]]

ErrorCategory = Literal[
    "quota_exhausted",
    "queue_delay",
    "timeout",
    "auth_error",
    "space_unavailable",
    "network_error",
    "remote_error",
]


def check_gradio_client_compatibility() -> Dict[str, Any]:
    """Inspect the installed gradio_client package for API compatibility."""
    version = getattr(gradio_client, "__version__", "unknown")
    init_params = inspect.signature(Client.__init__).parameters
    return {
        "version": str(version),
        "token_param": "token" if "token" in init_params else ("hf_token" if "hf_token" in init_params else None),
        "supports_download_files": "download_files" in init_params,
        "supports_httpx_kwargs": "httpx_kwargs" in init_params,
        "supports_submit": callable(getattr(Client, "submit", None)),
        "supports_predict": callable(getattr(Client, "predict", None)),
    }


class RemoteTryOnError(RuntimeError):
    """Categorized user-safe error for Hugging Face ZeroGPU inference failures."""

    def __init__(self, message: str, *, code: ErrorCategory = "remote_error") -> None:
        super().__init__(message)
        self.code: ErrorCategory = code


class RemoteTryOnClient:
    """Connects to the official FASHN VTON v1.5 Hugging Face Space via gradio_client."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._client: Optional[Client] = None
        self._client_space_id: Optional[str] = None
        self._client_token: Optional[str] = None

    @staticmethod
    def _clean_token(raw_token: Optional[str]) -> Optional[str]:
        if not raw_token:
            return None
        cleaned = raw_token.strip().strip('"').strip("'").strip()
        return cleaned or None

    def _get_client(self, *, download_dir: Optional[str] = None) -> Client:
        settings = get_settings()
        space_id = (settings.HF_SPACE_ID or "fashn-ai/fashn-vton-1.5").strip()
        token = self._clean_token(settings.HF_TOKEN)
        compat = check_gradio_client_compatibility()

        if (
            self._client is None
            or self._client_space_id != space_id
            or self._client_token != token
        ):
            logger.info(
                "Initializing gradio_client v%s for Hugging Face Space '%s' (authenticated=%s)",
                compat["version"],
                space_id,
                bool(token),
            )
            kwargs: Dict[str, Any] = {"verbose": False}
            if compat["token_param"] == "token":
                kwargs["token"] = token
            elif compat["token_param"] == "hf_token":
                kwargs["hf_token"] = token
            if compat["supports_httpx_kwargs"]:
                kwargs["httpx_kwargs"] = {"timeout": float(settings.INFERENCE_TIMEOUT_SECONDS)}
            if compat["supports_download_files"] and download_dir:
                kwargs["download_files"] = download_dir

            try:
                self._client = Client(space_id, **kwargs)
                self._client_space_id = space_id
                self._client_token = token
            except Exception as exc:
                code, msg = self.classify_remote_error(exc, space_id, has_token=bool(token))
                raise RemoteTryOnError(msg, code=code) from exc

        if download_dir and hasattr(self._client, "output_dir"):
            self._client.output_dir = download_dir
        return self._client

    def reset_client(self) -> None:
        self._client = None
        self._client_space_id = None
        self._client_token = None

    def predict(
        self,
        *,
        person_image: Image.Image,
        garment_image: Image.Image,
        category: Literal["tops", "bottoms", "one-pieces"],
        garment_photo_type: Literal["model", "flat-lay"],
        num_timesteps: int = 20,
        guidance_scale: float = 1.5,
        seed: int = 42,
        segmentation_free: bool = True,
        progress_callback: ProgressCallback = None,
    ) -> Image.Image:
        """
        Send validated person & garment images to Hugging Face Space /try_on endpoint.
        Tracks live queue/generation status, cleans temporary files, and NEVER auto-retries
        quota-exhausted requests.
        """
        settings = get_settings()
        space_id = (settings.HF_SPACE_ID or "fashn-ai/fashn-vton-1.5").strip()
        token = self._clean_token(settings.HF_TOKEN)
        timeout_seconds = max(30.0, float(settings.INFERENCE_TIMEOUT_SECONDS))

        with self._lock, tempfile.TemporaryDirectory(prefix="hf_vton_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            person_tmp = tmp_path / "person.png"
            garment_tmp = tmp_path / "garment.png"
            downloads_tmp = tmp_path / "downloads"
            downloads_tmp.mkdir(parents=True, exist_ok=True)

            person_image.convert("RGB").save(person_tmp, format="PNG")
            garment_image.convert("RGB").save(garment_tmp, format="PNG")

            client: Optional[Client] = None
            prev_output_dir: Optional[str] = None
            result: object = None
            try:
                if progress_callback:
                    progress_callback("Connecting to Hugging Face ZeroGPU Space", 15)

                client = self._get_client(download_dir=str(downloads_tmp))
                prev_output_dir = getattr(client, "output_dir", None)
                if hasattr(client, "output_dir"):
                    client.output_dir = str(downloads_tmp)

                compat = check_gradio_client_compatibility()
                call_kwargs = {
                    "person_image": handle_file(str(person_tmp)),
                    "garment_image": handle_file(str(garment_tmp)),
                    "category": category,
                    "garment_photo_type": garment_photo_type,
                    "num_timesteps": int(num_timesteps),
                    "guidance_scale": float(guidance_scale),
                    "seed": int(seed),
                    "segmentation_free": bool(segmentation_free),
                    "api_name": "/try_on",
                }

                if compat["supports_submit"] and hasattr(client, "submit"):
                    result = self._run_with_progress(
                        client=client,
                        call_kwargs=call_kwargs,
                        space_id=space_id,
                        timeout_seconds=timeout_seconds,
                        progress_callback=progress_callback,
                    )
                else:
                    if progress_callback:
                        progress_callback(f"Running FASHN VTON v1.5 on {space_id}", 45)
                    result = client.predict(**call_kwargs)

                return self._load_gradio_result_image(result)
            except RemoteTryOnError:
                raise
            except Exception as exc:
                # Reset cached client in case SSE/session expired or transport failed
                self.reset_client()
                code, msg = self.classify_remote_error(exc, space_id, has_token=bool(token))
                raise RemoteTryOnError(msg, code=code) from exc
            finally:
                if client is not None and prev_output_dir and hasattr(client, "output_dir"):
                    client.output_dir = prev_output_dir
                self._cleanup_result_temp_artifact(result, downloads_tmp)
                shutil.rmtree(downloads_tmp, ignore_errors=True)

    @staticmethod
    def _run_with_progress(
        *,
        client: Client,
        call_kwargs: Dict[str, Any],
        space_id: str,
        timeout_seconds: float,
        progress_callback: ProgressCallback,
    ) -> object:
        job = client.submit(**call_kwargs)
        started = time.monotonic()
        last_msg: Optional[str] = None
        last_pct: Optional[int] = None

        while not job.done():
            elapsed = time.monotonic() - started
            if elapsed > timeout_seconds:
                try:
                    job.cancel()
                except Exception:
                    pass
                raise RemoteTryOnError(
                    (
                        f"Remote GPU inference on '{space_id}' timed out after {int(timeout_seconds)} seconds. "
                        "Please retry with Fast Preview (20 steps) or try again when GPU traffic is lower."
                    ),
                    code="timeout",
                )

            msg, pct = RemoteTryOnClient._describe_status(job, space_id)
            if progress_callback and (msg != last_msg or pct != last_pct):
                progress_callback(msg, pct)
                last_msg, last_pct = msg, pct

            # Detect explicit full queue early if reported
            try:
                st = job.status()
                code_str = str(getattr(st.code, "value", st.code)).upper()
                if "QUEUE_FULL" in code_str:
                    try:
                        job.cancel()
                    except Exception:
                        pass
                    raise RemoteTryOnError(
                        f"Hugging Face ZeroGPU queue on '{space_id}' is currently full. Please wait a moment and retry.",
                        code="queue_delay",
                    )
            except RemoteTryOnError:
                raise
            except Exception:
                pass

            time.sleep(0.6)

        remaining = max(5.0, timeout_seconds - (time.monotonic() - started))
        return job.result(timeout=remaining)

    @staticmethod
    def _describe_status(job: Any, space_id: str) -> Tuple[str, int]:
        try:
            st = job.status()
        except Exception:
            return f"Running FASHN VTON v1.5 on {space_id}", 45

        code_val = str(getattr(st.code, "value", getattr(st, "code", ""))).upper()
        rank = getattr(st, "rank", None)
        queue_size = getattr(st, "queue_size", None)
        eta = getattr(st, "eta", None)
        progress_data = getattr(st, "progress_data", None)

        if "IN_QUEUE" in code_val or "JOINING_QUEUE" in code_val:
            pos = f"position {int(rank) + 1}" if rank is not None else "in queue"
            q_total = f" of {int(queue_size)}" if queue_size is not None else ""
            eta_str = f" (~{int(round(float(eta)))}s ETA)" if eta is not None else ""
            return f"Waiting in ZeroGPU queue ({pos}{q_total}){eta_str}", 25
        if "SENDING_DATA" in code_val:
            return "Uploading images to Hugging Face ZeroGPU", 40
        if "STARTING" in code_val:
            return "Allocating ZeroGPU worker", 20
        if progress_data:
            try:
                unit = progress_data[-1]
                prog = getattr(unit, "progress", None)
                desc = getattr(unit, "desc", None) or "Generating outfit on ZeroGPU"
                if prog is not None:
                    pct = max(45, min(88, int(45 + float(prog) * 43)))
                    return f"{desc} ({int(round(float(prog) * 100))}%)", pct
                if getattr(unit, "index", None) is not None and getattr(unit, "length", None):
                    idx = int(unit.index)
                    length = max(1, int(unit.length))
                    frac = min(1.0, idx / length)
                    pct = max(45, min(88, int(45 + frac * 43)))
                    return f"{desc} (step {idx}/{length})", pct
            except Exception:
                pass
        if "PROCESSING" in code_val or "PROGRESS" in code_val or "ITERATING" in code_val:
            return "Generating outfit on Hugging Face ZeroGPU", 65
        if "FINISHED" in code_val:
            return "Applying automatic face and background preservation", 90
        return f"Running FASHN VTON v1.5 on {space_id}", 50

    @staticmethod
    def _cleanup_result_temp_artifact(result: object, expected_parent: Path) -> None:
        if isinstance(result, dict):
            path_val = result.get("path")
            if isinstance(path_val, str) and path_val:
                p = Path(path_val)
                if p.is_file() and expected_parent not in p.parents:
                    p.unlink(missing_ok=True)
        elif isinstance(result, str) and result:
            p = Path(result)
            if p.is_file() and expected_parent not in p.parents:
                p.unlink(missing_ok=True)

    @staticmethod
    def _load_gradio_result_image(result: object) -> Image.Image:
        if isinstance(result, (list, tuple)) and result:
            result = result[0]

        if isinstance(result, dict):
            local_path = result.get("path")
            if local_path and Path(local_path).is_file():
                img, _ = open_validated_image(Path(local_path).read_bytes())
                return img
            url = result.get("url")
            if url:
                with httpx.Client(timeout=30.0, follow_redirects=True) as http:
                    resp = http.get(url)
                    resp.raise_for_status()
                    img, _ = open_validated_image(resp.content)
                    return img
        elif isinstance(result, str) and Path(result).is_file():
            img, _ = open_validated_image(Path(result).read_bytes())
            return img

        raise RemoteTryOnError(
            "Hugging Face Space returned an unexpected output format instead of a generated image.",
            code="remote_error",
        )

    @staticmethod
    def classify_remote_error(
        exc: Exception,
        space_id: str,
        *,
        has_token: bool = True,
    ) -> Tuple[ErrorCategory, str]:
        raw = str(exc).strip()
        lower = raw.lower()

        if any(
            k in lower
            for k in (
                "quota",
                "zerogpu",
                "runs limit",
                "429",
                "rate limit",
                "too many requests",
                "subscribe to hugging face pro",
            )
        ):
            return (
                "quota_exhausted",
                "Hugging Face ZeroGPU quota has been exhausted for now (automatic retries disabled). "
                "Please wait for quota reset, upgrade HF ZeroGPU quota, or use AI_PROVIDER=local on a CUDA GPU.",
            )

        if isinstance(exc, AuthenticationError) or any(
            k in lower
            for k in (
                "401",
                "403",
                "unauthorized",
                "invalid token",
                "expired token",
                "gated",
                "authentication",
                "forbidden",
                "if it is a private space, please provide a hugging face token",
            )
        ):
            hint = (
                "Please verify HF_TOKEN in backend/.env and ensure it has valid read access."
                if has_token
                else "HF_TOKEN is not configured in backend/.env."
            )
            return (
                "auth_error",
                f"Authentication failed while connecting to Hugging Face Space '{space_id}'. {hint}",
            )

        if any(
            k in lower
            for k in (
                "queue is full",
                "queue_full",
                "too many users in queue",
                "no gpu was available",
                "gpu task aborted",
                "gpu duration limit",
                "capacity",
            )
        ):
            return (
                "queue_delay",
                f"Hugging Face ZeroGPU queue on '{space_id}' is heavily loaded or full right now. "
                "Please wait a minute and retry manually.",
            )

        if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or any(
            k in lower for k in ("timeout", "timed out", "readtimeout", "connecttimeout", "write timeout")
        ):
            return (
                "timeout",
                f"Remote GPU inference on '{space_id}' timed out. "
                "Please retry with Fast Preview (20 steps) or try again shortly.",
            )

        if any(
            k in lower
            for k in (
                "paused",
                "sleeping",
                "building",
                "invalid state",
                "502",
                "503",
                "504",
                "bad gateway",
                "upstream",
            )
        ):
            return (
                "space_unavailable",
                f"Hugging Face Space '{space_id}' is temporarily unavailable, sleeping, or rebuilding. "
                "Please wait a moment and try again.",
            )

        if isinstance(exc, httpx.ConnectError) or any(
            k in lower
            for k in (
                "connection",
                "connecterror",
                "name resolution",
                "getaddrinfo",
                "network",
                "ssl",
            )
        ):
            return (
                "network_error",
                f"Could not reach Hugging Face Space '{space_id}' due to a network or connection error.",
            )

        # Avoid reflecting long HTML/JSON tracebacks or internal headers
        summary = raw.splitlines()[0][:240] if raw else exc.__class__.__name__
        if isinstance(exc, AppError):
            return ("remote_error", f"Remote ZeroGPU Space '{space_id}' error: {summary}")
        return ("remote_error", f"Remote ZeroGPU inference failed ({space_id}): {summary}")

    @staticmethod
    def _format_remote_error(exc: Exception, space_id: str) -> str:
        _, msg = RemoteTryOnClient.classify_remote_error(exc, space_id)
        return msg


remote_tryon_client = RemoteTryOnClient()
