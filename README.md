# Backend — FastAPI & FASHN VTON v1.5

See the root [README.md](../README.md) for full system overview.

## Directory Layout

- `app/core/`: Environment config (`config.py`), MongoDB manager (`database.py`), JWT & bcrypt security (`security.py`).
- `app/ai/`: Model lifespan loader (`model_loader.py`), FASHN VTON local/remote engine (`virtual_tryon.py`), Hugging Face ZeroGPU client (`remote_tryon.py`), automatic face preservation (`face_preservation.py`), human parsing (`human_parsing.py`), category mask compositing (`clothing_segmentation.py`), and image validation (`image_processor.py`).
- `app/routes/`: `auth.py`, `products.py`, `tryon.py`, `cart.py`, `wishlist.py`, `orders.py`, `admin.py`.
- `app/services/`: `auth_service.py`, `product_service.py`, `tryon_service.py`, `storage_service.py`, `job_service.py`.
- `scripts/`: `check_model.py`, `test_prediction.py`, `seed_products.py`.

## AI Provider Configuration (`backend/.env`)

- `AI_PROVIDER=huggingface`: Uses remote Hugging Face ZeroGPU (`HF_SPACE_ID=fashn-ai/fashn-vton-1.5`) authenticated server-side with `HF_TOKEN` via `gradio_client` (never exposed to the frontend). Quota-exhausted requests fail cleanly without automatic retries; queue position/progress and categorized errors (quota, queue, timeout, auth) are surfaced in job status.
- `AI_PROVIDER=local`: Uses your local `FASHN_VTON_1_5_Model` (`MODEL_WEIGHTS_PATH`, `MODEL_DEVICE=cuda`).
- Temporary person uploads and remote download folders are automatically deleted right after inference finishes (unless `retain_person_image=true`).

## Run Commands

```powershell
# From d:\clothing_website\backend
python scripts/check_model.py
python scripts/seed_products.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Tests

```powershell
pytest -v
```
