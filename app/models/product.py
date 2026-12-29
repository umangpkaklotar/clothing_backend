"""MongoDB document builders for products and product_variants."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid


def new_product_document(
    *,
    seller_id: str,
    store_id: str,
    name: str,
    description: str,
    brand: str,
    gender: str,
    category: str,
    subcategory: str,
    sku: str,
    regular_price: float,
    selling_price: float,
    material: str,
    shipping_info: str,
    images: List[Dict[str, str]],
    tryon_image: Dict[str, str],
    vton_category: str,
    garment_photo_type: str,
    tryon_enabled: bool = True,
    status: str = "active",
    size_chart: Optional[List[Dict[str, Any]]] = None,
    sizes: Optional[List[str]] = None,
    colors: Optional[List[str]] = None,
    total_stock: int = 0,
    product_id: Optional[str] = None,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    reg = round(float(regular_price), 2)
    sell = round(float(selling_price), 2)
    discount_pct = round(max(0.0, (reg - sell) / reg * 100.0), 1) if reg > 0 and sell < reg else 0.0

    gallery_urls = [img["image_url"] for img in images if img.get("image_url")]
    tryon_url = tryon_image.get("image_url", "") if tryon_image else (gallery_urls[0] if gallery_urls else "")

    return {
        "id": product_id or str(uuid.uuid4()),
        "seller_id": seller_id,
        "store_id": store_id,
        "name": name.strip(),
        "description": description.strip(),
        "brand": brand.strip(),
        "gender": gender.strip().lower(),
        "category": category.strip(),
        "subcategory": subcategory.strip(),
        "sku": sku.strip().upper(),
        "regular_price": reg,
        "selling_price": sell,
        "price": reg,  # Compatibility alias for existing storefront components
        "discount_price": sell if sell < reg else None,
        "discount_percent": discount_pct,
        "material": material.strip(),
        "shipping_info": shipping_info.strip(),
        "images": images,  # [{"image_url": "...", "public_id": "..."}]
        "tryon_image": tryon_image,
        "gallery_images": gallery_urls,
        "garment_image": tryon_url,
        "vton_category": vton_category,
        "garment_photo_type": garment_photo_type,
        "tryon_enabled": bool(tryon_enabled),
        "size_chart": size_chart or [],
        "sizes": sizes or [],
        "colors": colors or [],
        "total_stock": int(total_stock),
        "stock": int(total_stock),
        "status": status,  # active | inactive | draft
        "featured": False,
        "trending": False,
        "new_arrival": True,
        "created_at": now,
        "updated_at": now,
    }


def new_product_variant_document(
    *,
    product_id: str,
    seller_id: str,
    size: str,
    color: str,
    stock: int,
    sku: str,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "id": str(uuid.uuid4()),
        "product_id": product_id,
        "seller_id": seller_id,
        "size": size.strip(),
        "color": color.strip(),
        "stock": max(0, int(stock)),
        "sku": sku.strip().upper(),
        "created_at": now,
        "updated_at": now,
    }
