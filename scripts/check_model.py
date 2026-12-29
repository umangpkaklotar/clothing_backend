"""Verify FASHN VTON v1.5 weights, local package import, and GPU/CUDA compatibility."""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import torch

from app.core.config import get_settings


def main() -> int:
    settings = get_settings()
    weights_dir = settings.resolved_model_weights_path
    model_file = weights_dir / "model.safetensors"
    yolox_file = weights_dir / "dwpose" / "yolox_l.onnx"
    dwpose_file = weights_dir / "dwpose" / "dw-ll_ucoco_384.onnx"

    print("=== FASHN VTON v1.5 Model & Hardware Check ===")
    print(f"Backend directory   : {BACKEND_DIR}")
    print(f"Resolved weights dir: {weights_dir}")
    print(f"model.safetensors   : {'OK' if model_file.is_file() else 'MISSING'} ({model_file})")
    print(f"yolox_l.onnx        : {'OK' if yolox_file.is_file() else 'MISSING'} ({yolox_file})")
    print(f"dw-ll_ucoco_384.onnx: {'OK' if dwpose_file.is_file() else 'MISSING'} ({dwpose_file})")

    try:
        import fashn_vton
        from fashn_vton import TryOnPipeline  # noqa: F401
        import fashn_human_parser

        print(f"fashn_vton package  : OK (v{fashn_vton.__version__})")
        print(f"fashn_human_parser  : OK ({len(fashn_human_parser.LABELS_TO_IDS)} labels)")
    except Exception as exc:
        print(f"fashn_vton import   : FAILED ({exc})")
        return 1

    cuda_ok = torch.cuda.is_available()
    print(f"PyTorch version     : {torch.__version__}")
    print(f"CUDA available      : {cuda_ok}")
    if cuda_ok:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"GPU device          : {props.name} ({vram_gb:.2f} GB VRAM)")
        print(f"BF16 supported      : {torch.cuda.is_bf16_supported()}")
        if vram_gb < 11.0:
            print("WARNING: FASHN VTON v1.5 uses ~10.90 GB peak VRAM; smaller GPUs may require closing other apps.")
    else:
        print("INFO: CUDA is unavailable on this host. Website and non-AI APIs work normally; GPU required for inference.")

    all_files_ok = model_file.is_file() and yolox_file.is_file() and dwpose_file.is_file()
    return 0 if all_files_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
