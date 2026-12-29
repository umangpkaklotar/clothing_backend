"""Run a single-image FASHN VTON v1.5 prediction and face/clothing preservation test."""

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from PIL import Image
import torch

from app.ai.model_loader import model_manager
from app.ai.virtual_tryon import virtual_tryon_engine
from app.core.config import get_settings


def main() -> int:
    settings = get_settings()
    fashn_dir = settings.resolved_fashn_package_dir
    default_person = fashn_dir / "examples" / "data" / "model.webp"
    default_garment = fashn_dir / "examples" / "data" / "garment.webp"

    parser = argparse.ArgumentParser(description="Run single-image FASHN VTON v1.5 prediction test.")
    parser.add_argument("--person", type=str, default=str(default_person), help="Path to person image")
    parser.add_argument("--garment", type=str, default=str(default_garment), help="Path to garment image")
    parser.add_argument("--category", type=str, default="tops", choices=["tops", "bottoms", "one-pieces"])
    parser.add_argument("--photo-type", type=str, default="model", choices=["model", "flat-lay"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(BACKEND_DIR / "uploads" / "results" / "test_prediction.png"))
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU execution if CUDA is unavailable (slow)")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        print("ERROR: CUDA is unavailable. Pass --allow-cpu only for slow functional testing.")
        return 2

    if args.allow_cpu and not torch.cuda.is_available():
        settings.MODEL_DEVICE = "cpu"

    model_manager.load_at_startup()
    if not model_manager.loaded:
        print(f"ERROR: Could not load model: {model_manager.availability_message}")
        return 1

    person_img = Image.open(args.person).convert("RGB")
    garment_img = Image.open(args.garment).convert("RGB")

    output = virtual_tryon_engine.run_inference(
        person_image=person_img,
        garment_image=garment_img,
        category=args.category,
        garment_photo_type=args.photo_type,
        num_timesteps=args.steps,
        seed=args.seed,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output.final_image.save(out_path)
    print(f"Saved output to: {out_path}")
    print(f"Duration: {output.duration_seconds}s")
    print(f"Preservation metrics: {output.preservation_metrics}")
    if output.warnings:
        print(f"Warnings: {output.warnings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
