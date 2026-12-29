"""Excel (.xlsx) and CSV (.csv) bulk product import engine using Pandas, OpenPyXL, and Cloudinary."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid
import zipfile

from fastapi import HTTPException, status
import pandas as pd
from pymongo import DESCENDING
from pymongo.database import Database

from app.models.product import new_product_document, new_product_variant_document
from app.services.cloudinary_service import cloudinary_service
from app.utils.validators import (
    canonicalize_gender_category,
    normalize_gender,
    resolve_garment_photo_type,
    resolve_vton_category,
)

logger = logging.getLogger("app.services.bulk_import")

TEMPLATE_COLUMNS = [
    "product_name",
    "sku",
    "brand",
    "description",
    "gender",
    "category",
    "subcategory",
    "regular_price",
    "selling_price",
    "color",
    "size",
    "stock",
    "material",
    "image_url",
    "additional_image_urls",
    "tryon_image_url",
    "tryon_category",
    "garment_photo_type",
    "status",
]

REQUIRED_COLUMNS = {
    "product_name",
    "sku",
    "brand",
    "description",
    "gender",
    "category",
    "regular_price",
    "selling_price",
    "color",
    "size",
    "stock",
    "image_url",
}

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_ZIP_ENTRY_BYTES = 15 * 1024 * 1024


def generate_bulk_template(fmt: str = "xlsx") -> Tuple[bytes, str, str]:
    """Generate downloadable Excel or CSV template with example variant rows."""
    sample_rows = [
        {
            "product_name": "Tailored Oxford Shirt",
            "sku": "OXF-WHT-001",
            "brand": "Urban Tailors",
            "description": "100% combed cotton oxford button-down shirt for smart casual wear.",
            "gender": "men",
            "category": "Shirts",
            "subcategory": "Casual Shirts",
            "regular_price": 79.00,
            "selling_price": 59.00,
            "color": "White",
            "size": "M",
            "stock": 20,
            "material": "100% Cotton",
            "image_url": "https://images.unsplash.com/photo-1596755094514-f87e34085b2c?w=800",
            "additional_image_urls": "",
            "tryon_image_url": "https://images.unsplash.com/photo-1596755094514-f87e34085b2c?w=800",
            "tryon_category": "tops",
            "garment_photo_type": "flat-lay",
            "status": "active",
        },
        {
            "product_name": "Tailored Oxford Shirt",
            "sku": "OXF-WHT-001",
            "brand": "Urban Tailors",
            "description": "100% combed cotton oxford button-down shirt for smart casual wear.",
            "gender": "men",
            "category": "Shirts",
            "subcategory": "Casual Shirts",
            "regular_price": 79.00,
            "selling_price": 59.00,
            "color": "White",
            "size": "L",
            "stock": 15,
            "material": "100% Cotton",
            "image_url": "https://images.unsplash.com/photo-1596755094514-f87e34085b2c?w=800",
            "additional_image_urls": "",
            "tryon_image_url": "https://images.unsplash.com/photo-1596755094514-f87e34085b2c?w=800",
            "tryon_category": "tops",
            "garment_photo_type": "flat-lay",
            "status": "active",
        },
    ]
    df = pd.DataFrame(sample_rows, columns=TEMPLATE_COLUMNS)
    buf = io.BytesIO()
    if fmt.lower() == "csv":
        csv_text = df.to_csv(index=False)
        return csv_text.encode("utf-8"), "text/csv", "seller_bulk_upload_template.csv"

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Products")
    return (
        buf.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "seller_bulk_upload_template.xlsx",
    )


def _extract_zip_images(zip_bytes: Optional[bytes]) -> Dict[str, bytes]:
    if not zip_bytes:
        return {}
    images_by_name: Dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if ".." in info.filename or info.filename.startswith(("/", "\\")):
                    continue
                if info.file_size > MAX_ZIP_ENTRY_BYTES:
                    continue
                base = Path(info.filename).name
                if Path(base).suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
                    continue
                images_by_name[base.lower()] = zf.read(info)
    except zipfile.BadZipFile as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded images archive is not a valid ZIP file.",
        ) from exc
    return images_by_name


def _clean_cell(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _parse_bool(val: Any, default: bool = True) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"false", "0", "no", "off"}:
        return False
    if s in {"true", "1", "yes", "on"}:
        return True
    return default


def _parse_size_chart_entries(raw_val: Any) -> List[Dict[str, str]]:
    text = _clean_cell(raw_val)
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except Exception:
        return []

    items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    entries: List[Dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        entries.append(
            {
                "size": str(item.get("size", "")),
                "chest": str(item.get("Chest") or item.get("chest") or ""),
                "waist": str(item.get("Waist") or item.get("waist") or ""),
                "length": str(item.get("Front Length") or item.get("length") or item.get("age_group") or ""),
            }
        )
    return entries


def _make_variant_sku(base_sku: str, color: str, size: str) -> str:
    c_clean = re.sub(r"[^A-Z0-9]+", "", color.upper())[:6] or "CLR"
    s_clean = re.sub(r"[^A-Z0-9]+", "", size.upper())[:6] or "SZ"
    return f"{base_sku.upper()}-{c_clean}-{s_clean}"


def _upload_image_source(
    src: str,
    *,
    folder: str,
    zip_images: Dict[str, bytes],
) -> Dict[str, str]:
    cleaned = src.strip()
    if not cleaned:
        raise ValueError("Empty image reference.")

    base_key = Path(cleaned).name.lower()
    if not cleaned.lower().startswith(("http://", "https://")) and base_key in zip_images:
        return cloudinary_service.upload_bytes(zip_images[base_key], folder=folder, max_dim=1280)

    if cleaned.lower().startswith(("http://", "https://")):
        return cloudinary_service.download_and_upload_remote_url(cleaned, folder=folder, max_dim=1280)

    raise ValueError(
        f"Image '{cleaned}' is neither a valid http(s) URL nor found in the uploaded ZIP archive."
    )


def run_bulk_import(
    db: Database,
    *,
    seller_profile: Dict[str, Any],
    file_bytes: bytes,
    filename: str,
    mode: str = "create",
    zip_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    seller_id = seller_profile["seller_id"]
    store_id = seller_profile["store_id"]
    suffix = Path(filename or "").suffix.lower()
    if suffix not in {".xlsx", ".csv"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported bulk file format. Upload .xlsx or .csv.",
        )
    if mode not in {"create", "update"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Import mode must be 'create' or 'update'.")

    try:
        if suffix == ".csv":
            df = pd.read_csv(io.BytesIO(file_bytes))
        else:
            df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to parse spreadsheet: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing required columns: {', '.join(missing_cols)}",
        )
    if df.empty:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded spreadsheet has no data rows.")

    zip_images = _extract_zip_images(zip_bytes)

    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    total_rows = int(len(df))
    import_doc: Dict[str, Any] = {
        "job_id": job_id,
        "seller_id": seller_id,
        "filename": filename,
        "mode": mode,
        "status": "Processing",
        "total_rows": total_rows,
        "processed_rows": 0,
        "success_count": 0,
        "failed_count": 0,
        "created_products": 0,
        "updated_products": 0,
        "errors": [],
        "created_at": now,
        "updated_at": now,
    }
    db["bulk_imports"].insert_one(import_doc)

    row_errors: List[Dict[str, Any]] = []
    valid_rows_by_product: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, row in df.iterrows():
        row_num = int(idx) + 2
        row_sku_raw = _clean_cell(row.get("sku")).upper()
        base_sku_raw = _clean_cell(row.get("base_sku")).upper() or row_sku_raw
        variant_sku_raw = _clean_cell(row.get("variant_sku")).upper() or (
            row_sku_raw if base_sku_raw != row_sku_raw else ""
        )
        try:
            name = _clean_cell(row.get("product_name"))
            brand = _clean_cell(row.get("brand"))
            desc = _clean_cell(row.get("description"))
            gender_raw = _clean_cell(row.get("gender"))
            category_raw = _clean_cell(row.get("category"))
            subcategory = _clean_cell(row.get("subcategory"))
            color = _clean_cell(row.get("color"))
            size = _clean_cell(row.get("size"))
            material = _clean_cell(row.get("material"))
            shipping_info = _clean_cell(row.get("shipping_information")) or "Dispatches within 2-4 business days"
            image_url = _clean_cell(row.get("image_url"))
            extra_urls_raw = _clean_cell(row.get("additional_image_urls"))
            tryon_url = _clean_cell(row.get("tryon_image_url")) or image_url
            tryon_cat_raw = _clean_cell(row.get("tryon_category")).lower()
            photo_type_raw = _clean_cell(row.get("garment_photo_type")).lower() or "flat-lay"
            status_raw = _clean_cell(row.get("status")).lower() or "active"
            tryon_enabled = _parse_bool(row.get("enable_virtual_tryon"), default=True)
            size_chart_entries = _parse_size_chart_entries(row.get("size_chart"))

            if not all([name, base_sku_raw, brand, desc, gender_raw, category_raw, color, size, image_url]):
                raise ValueError("Missing one or more required fields.")

            gender = normalize_gender(gender_raw)
            canonical_cat = canonicalize_gender_category(gender, category_raw)
            vton_cat = resolve_vton_category(canonical_cat, tryon_cat_raw or None)
            photo_type = resolve_garment_photo_type(photo_type_raw)

            if status_raw not in {"active", "inactive", "draft"}:
                raise ValueError("Status must be active, inactive, or draft.")

            try:
                reg_price = float(row.get("regular_price"))
                sell_price = float(row.get("selling_price"))
            except (TypeError, ValueError) as exc:
                raise ValueError("regular_price and selling_price must be valid numbers.") from exc
            if reg_price <= 0 or sell_price <= 0:
                raise ValueError("Prices must be greater than zero.")
            if sell_price > reg_price:
                raise ValueError("selling_price cannot exceed regular_price.")

            try:
                stock = int(float(row.get("stock")))
            except (TypeError, ValueError) as exc:
                raise ValueError("stock must be an integer.") from exc
            if stock < 0:
                raise ValueError("stock cannot be negative.")

            extra_urls = [u.strip() for u in re.split(r"[,;|]", extra_urls_raw) if u.strip()]
            for fallback_col in ("image_2_url", "image_3_url", "image_4_url"):
                fb = _clean_cell(row.get(fallback_col))
                if fb and fb not in extra_urls and fb != image_url:
                    extra_urls.append(fb)

            valid_rows_by_product[base_sku_raw].append(
                {
                    "row_num": row_num,
                    "product_name": name,
                    "base_sku": base_sku_raw,
                    "variant_sku": variant_sku_raw,
                    "brand": brand,
                    "description": desc,
                    "gender": gender,
                    "category": canonical_cat,
                    "subcategory": subcategory,
                    "regular_price": reg_price,
                    "selling_price": sell_price,
                    "color": color,
                    "size": size,
                    "stock": stock,
                    "material": material,
                    "shipping_info": shipping_info,
                    "image_url": image_url,
                    "additional_image_urls": extra_urls,
                    "tryon_image_url": tryon_url,
                    "vton_category": vton_cat,
                    "garment_photo_type": photo_type,
                    "tryon_enabled": tryon_enabled,
                    "size_chart_entries": size_chart_entries,
                    "status": status_raw,
                }
            )
        except Exception as exc:
            row_errors.append({"row": row_num, "sku": row_sku_raw or base_sku_raw, "error": str(exc)})

    state_lock = threading.Lock()
    counters = {"success_rows": 0, "created_count": 0, "updated_count": 0}

    def _process_product_group(item: Tuple[str, List[Dict[str, Any]]]) -> None:
        base_sku, rows = item
        first = rows[0]
        uploaded_assets: List[Dict[str, str]] = []

        seen_pairs = set()
        dup_errors: List[Dict[str, Any]] = []
        for r in rows:
            pair = (r["size"].lower(), r["color"].lower())
            if pair in seen_pairs:
                dup_errors.append(
                    {
                        "row": r["row_num"],
                        "sku": base_sku,
                        "error": f"Duplicate variant size/color ({r['size']}/{r['color']}) for SKU '{base_sku}'.",
                    }
                )
            seen_pairs.add(pair)
        if dup_errors:
            with state_lock:
                row_errors.extend(dup_errors)
            return

        existing_prod = db["products"].find_one({"seller_id": seller_id, "sku": base_sku}, {"_id": 0})
        if existing_prod and mode == "create":
            with state_lock:
                for r in rows:
                    row_errors.append(
                        {
                            "row": r["row_num"],
                            "sku": base_sku,
                            "error": f"Product SKU '{base_sku}' already exists. Use 'update' mode to modify existing products.",
                        }
                    )
            return

        product_id = existing_prod["id"] if existing_prod else str(uuid.uuid4())
        folder = cloudinary_service.seller_product_folder(seller_id, product_id)

        try:
            url_cache: Dict[str, Dict[str, str]] = {}

            def get_or_upload(src: str) -> Dict[str, str]:
                if src in url_cache:
                    return url_cache[src]
                asset = _upload_image_source(src, folder=folder, zip_images=zip_images)
                url_cache[src] = asset
                uploaded_assets.append(asset)
                return asset

            primary_asset = get_or_upload(first["image_url"])
            gallery_assets = [primary_asset]
            for extra in first["additional_image_urls"][:5]:
                ex_asset = get_or_upload(extra)
                if ex_asset["image_url"] not in {g["image_url"] for g in gallery_assets}:
                    gallery_assets.append(ex_asset)

            tryon_asset = get_or_upload(first["tryon_image_url"])

            variant_docs: List[Dict[str, Any]] = []
            size_chart_by_size: Dict[str, Dict[str, str]] = {}
            seen_var_skus = set()
            for r in rows:
                var_sku = r["variant_sku"] or _make_variant_sku(base_sku, r["color"], r["size"])
                if var_sku in seen_var_skus:
                    var_sku = _make_variant_sku(base_sku, r["color"], r["size"])
                seen_var_skus.add(var_sku)
                variant_docs.append(
                    new_product_variant_document(
                        product_id=product_id,
                        seller_id=seller_id,
                        size=r["size"],
                        color=r["color"],
                        stock=r["stock"],
                        sku=var_sku,
                    )
                )
                for entry in r.get("size_chart_entries", []):
                    key = entry.get("size") or str(len(size_chart_by_size))
                    size_chart_by_size.setdefault(key, entry)
            size_chart_rows = list(size_chart_by_size.values())

            sizes = list(dict.fromkeys(v["size"] for v in variant_docs))
            colors = list(dict.fromkeys(v["color"] for v in variant_docs))
            total_stock = sum(int(v["stock"]) for v in variant_docs)

            if existing_prod:
                for old_img in existing_prod.get("images", []):
                    cloudinary_service.delete_image(old_img.get("public_id"))
                old_tryon_pid = (existing_prod.get("tryon_image") or {}).get("public_id")
                if old_tryon_pid:
                    cloudinary_service.delete_image(old_tryon_pid)

                reg = round(float(first["regular_price"]), 2)
                sell = round(float(first["selling_price"]), 2)
                disc_pct = round(max(0.0, (reg - sell) / reg * 100.0), 1) if sell < reg else 0.0
                db["products"].update_one(
                    {"id": product_id},
                    {
                        "$set": {
                            "name": first["product_name"],
                            "description": first["description"],
                            "brand": first["brand"],
                            "gender": first["gender"],
                            "category": first["category"],
                            "subcategory": first["subcategory"],
                            "regular_price": reg,
                            "selling_price": sell,
                            "price": reg,
                            "discount_price": sell if sell < reg else None,
                            "discount_percent": disc_pct,
                            "material": first["material"],
                            "shipping_info": first["shipping_info"],
                            "images": gallery_assets,
                            "tryon_image": tryon_asset,
                            "gallery_images": [a["image_url"] for a in gallery_assets],
                            "garment_image": tryon_asset["image_url"],
                            "vton_category": first["vton_category"],
                            "garment_photo_type": first["garment_photo_type"],
                            "tryon_enabled": first["tryon_enabled"],
                            "size_chart": size_chart_rows,
                            "status": first["status"],
                            "sizes": sizes,
                            "colors": colors,
                            "total_stock": total_stock,
                            "stock": total_stock,
                            "updated_at": datetime.now(timezone.utc),
                        }
                    },
                )
                db["product_variants"].delete_many({"product_id": product_id, "seller_id": seller_id})
                db["product_variants"].insert_many(variant_docs)
                with state_lock:
                    counters["updated_count"] += 1
                    counters["success_rows"] += len(rows)
            else:
                prod_doc = new_product_document(
                    product_id=product_id,
                    seller_id=seller_id,
                    store_id=store_id,
                    name=first["product_name"],
                    description=first["description"],
                    brand=first["brand"],
                    gender=first["gender"],
                    category=first["category"],
                    subcategory=first["subcategory"],
                    sku=base_sku,
                    regular_price=first["regular_price"],
                    selling_price=first["selling_price"],
                    material=first["material"],
                    shipping_info=first["shipping_info"],
                    images=gallery_assets,
                    tryon_image=tryon_asset,
                    vton_category=first["vton_category"],
                    garment_photo_type=first["garment_photo_type"],
                    tryon_enabled=first["tryon_enabled"],
                    status=first["status"],
                    size_chart=size_chart_rows,
                    sizes=sizes,
                    colors=colors,
                    total_stock=total_stock,
                )
                db["products"].insert_one(prod_doc)
                db["product_variants"].insert_many(variant_docs)
                with state_lock:
                    counters["created_count"] += 1
                    counters["success_rows"] += len(rows)
        except Exception as exc:
            cloudinary_service.cleanup_uploaded(uploaded_assets)
            with state_lock:
                for r in rows:
                    row_errors.append({"row": r["row_num"], "sku": base_sku, "error": str(exc)})

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_process_product_group, list(valid_rows_by_product.items())))

    success_rows = counters["success_rows"]
    created_count = counters["created_count"]
    updated_count = counters["updated_count"]
    failed_rows = len(row_errors)
    final_status = (
        "Completed"
        if failed_rows == 0
        else ("Completed with errors" if success_rows > 0 else "Failed")
    )
    completed_at = datetime.now(timezone.utc)
    db["bulk_imports"].update_one(
        {"job_id": job_id},
        {
            "$set": {
                "status": final_status,
                "processed_rows": total_rows,
                "success_count": success_rows,
                "failed_count": failed_rows,
                "created_products": created_count,
                "updated_products": updated_count,
                "errors": sorted(row_errors, key=lambda e: e["row"]),
                "updated_at": completed_at,
                "completed_at": completed_at,
            }
        },
    )
    return db["bulk_imports"].find_one({"job_id": job_id}, {"_id": 0})  # type: ignore[return-value]


def list_bulk_imports(db: Database, seller_id: str) -> List[Dict[str, Any]]:
    return list(
        db["bulk_imports"]
        .find({"seller_id": seller_id}, {"_id": 0})
        .sort("created_at", DESCENDING)
        .limit(50)
    )


def get_bulk_import_job(db: Database, seller_id: str, job_id: str) -> Dict[str, Any]:
    job = db["bulk_imports"].find_one({"job_id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Bulk import job not found.")
    if job["seller_id"] != seller_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return job


def generate_error_report_csv(job: Dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["row", "sku", "error"])
    writer.writeheader()
    for err in job.get("errors", []):
        writer.writerow(
            {
                "row": err.get("row", ""),
                "sku": err.get("sku", ""),
                "error": err.get("error", ""),
            }
        )
    return buf.getvalue().encode("utf-8")
