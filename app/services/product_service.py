"""Multi-vendor product catalogue, variant inventory, and seller store resolution."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.models.product import new_product_document, new_product_variant_document
from app.schemas.product import ProductCreateRequest, ProductUpdateRequest, VariantInputSchema
from app.services.cloudinary_service import cloudinary_service
from app.utils.validators import (
    canonicalize_gender_category,
    escape_regex,
    normalize_gender,
    resolve_garment_photo_type,
    resolve_vton_category,
)


def _hydrate_products(db: Database, raw_products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not raw_products:
        return []

    seller_ids = list({p["seller_id"] for p in raw_products if p.get("seller_id")})
    product_ids = [p["id"] for p in raw_products]

    sellers = list(db["seller_profiles"].find({"seller_id": {"$in": seller_ids}}, {"_id": 0}))
    seller_map = {s["seller_id"]: s for s in sellers}

    variants = list(db["product_variants"].find({"product_id": {"$in": product_ids}}, {"_id": 0}))
    variants_by_prod: Dict[str, List[Dict[str, Any]]] = {}
    for v in variants:
        variants_by_prod.setdefault(v["product_id"], []).append(v)

    hydrated: List[Dict[str, Any]] = []
    for prod in raw_products:
        prod.pop("_id", None)
        seller = seller_map.get(prod.get("seller_id", ""), {})
        prod_variants = variants_by_prod.get(prod["id"], [])
        prod["store_name"] = seller.get("store_name", "Verified Store")
        prod["variants"] = prod_variants
        if prod_variants:
            prod["sizes"] = list(dict.fromkeys(v["size"] for v in prod_variants))
            prod["colors"] = list(dict.fromkeys(v["color"] for v in prod_variants))
            total_stock = sum(int(v.get("stock", 0)) for v in prod_variants)
            prod["total_stock"] = total_stock
            prod["stock"] = total_stock
        hydrated.append(prod)
    return hydrated


def list_public_products(
    db: Database,
    *,
    gender: Optional[str] = None,
    category: Optional[str] = None,
    vton_category: Optional[str] = None,
    seller_id: Optional[str] = None,
    size: Optional[str] = None,
    color: Optional[str] = None,
    search: Optional[str] = None,
    featured: Optional[bool] = None,
    trending: Optional[bool] = None,
    new_arrival: Optional[bool] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    sort_by: str = "newest",
    page: int = 1,
    limit: int = 24,
) -> Tuple[List[Dict[str, Any]], int]:
    """List only active products belonging to approved sellers."""
    approved_sellers = [
        s["seller_id"] for s in db["seller_profiles"].find({"status": "approved"}, {"seller_id": 1, "_id": 0})
    ]
    if not approved_sellers:
        return [], 0

    query: Dict[str, Any] = {
        "status": "active",
        "seller_id": {"$in": approved_sellers},
    }

    if seller_id:
        # Resolve store_id -> seller_id if store_id was passed
        sp = db["seller_profiles"].find_one(
            {"$or": [{"seller_id": seller_id}, {"store_id": seller_id}], "status": "approved"},
            {"seller_id": 1, "_id": 0},
        )
        if not sp:
            return [], 0
        query["seller_id"] = sp["seller_id"]

    if gender and gender.lower() != "all":
        try:
            g_norm = normalize_gender(gender)
        except ValueError:
            g_norm = gender.strip().lower()
        if g_norm == "kids":
            query["gender"] = {"$in": ["kids", "boys", "girls"]}
        else:
            query["gender"] = g_norm

    if category and category.lower() != "all":
        query["category"] = {"$regex": f"^{escape_regex(category)}$", "$options": "i"}

    if vton_category and vton_category.lower() != "all":
        query["vton_category"] = vton_category.strip().lower()

    if size and size.lower() != "all":
        query["sizes"] = size.strip()

    if color and color.lower() != "all":
        query["colors"] = {"$regex": f"^{escape_regex(color)}$", "$options": "i"}

    if featured is not None:
        query["featured"] = featured
    if trending is not None:
        query["trending"] = trending
    if new_arrival is not None:
        query["new_arrival"] = new_arrival

    if min_price is not None or max_price is not None:
        price_filter: Dict[str, Any] = {}
        if min_price is not None:
            price_filter["$gte"] = min_price
        if max_price is not None:
            price_filter["$lte"] = max_price
        query["selling_price"] = price_filter

    if search and search.strip():
        pattern = escape_regex(search)
        query["$or"] = [
            {"name": {"$regex": pattern, "$options": "i"}},
            {"description": {"$regex": pattern, "$options": "i"}},
            {"brand": {"$regex": pattern, "$options": "i"}},
            {"category": {"$regex": pattern, "$options": "i"}},
        ]

    sort_spec = [("created_at", DESCENDING)]
    if sort_by == "price_asc":
        sort_spec = [("selling_price", ASCENDING)]
    elif sort_by == "price_desc":
        sort_spec = [("selling_price", DESCENDING)]
    elif sort_by == "name_asc":
        sort_spec = [("name", ASCENDING)]
    elif sort_by == "trending":
        sort_spec = [("trending", DESCENDING), ("created_at", DESCENDING)]

    total = db["products"].count_documents(query)
    skip = max(0, (page - 1) * limit)
    raw = list(db["products"].find(query, {"_id": 0}).sort(sort_spec).skip(skip).limit(limit))
    return _hydrate_products(db, raw), total


def list_seller_products(
    db: Database,
    *,
    seller_id: str,
    status_filter: Optional[str] = None,
    search: Optional[str] = None,
) -> List[Dict[str, Any]]:
    query: Dict[str, Any] = {"seller_id": seller_id}
    if status_filter and status_filter != "all":
        query["status"] = status_filter
    if search and search.strip():
        pat = escape_regex(search)
        query["$or"] = [
            {"name": {"$regex": pat, "$options": "i"}},
            {"sku": {"$regex": pat, "$options": "i"}},
            {"brand": {"$regex": pat, "$options": "i"}},
        ]
    raw = list(db["products"].find(query, {"_id": 0}).sort("created_at", DESCENDING))
    return _hydrate_products(db, raw)


def get_product_by_id(db: Database, product_id: str, *, include_inactive_for_seller: Optional[str] = None, is_admin: bool = False) -> Dict[str, Any]:
    prod = db["products"].find_one({"id": product_id}, {"_id": 0})
    if not prod:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Product '{product_id}' not found.")

    if not is_admin and include_inactive_for_seller != prod.get("seller_id"):
        if prod.get("status") != "active":
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product is unavailable.")
        seller = db["seller_profiles"].find_one({"seller_id": prod.get("seller_id")}, {"_id": 0})
        if not seller or seller.get("status") != "approved":
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product store is unavailable.")

    return _hydrate_products(db, [prod])[0]


def _sync_product_variants(
    db: Database,
    *,
    product_id: str,
    seller_id: str,
    variants: List[VariantInputSchema],
) -> Tuple[List[str], List[str], int]:
    seen_pairs = set()
    seen_skus = set()
    variant_docs: List[Dict[str, Any]] = []
    for v in variants:
        pair = (v.size.strip().lower(), v.color.strip().lower())
        sku_up = v.sku.strip().upper()
        if pair in seen_pairs:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate size/color variant: {v.size} / {v.color}",
            )
        if sku_up in seen_skus:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate variant SKU in request: {sku_up}",
            )
        seen_pairs.add(pair)
        seen_skus.add(sku_up)
        variant_docs.append(
            new_product_variant_document(
                product_id=product_id,
                seller_id=seller_id,
                size=v.size,
                color=v.color,
                stock=v.stock,
                sku=sku_up,
            )
        )

    # Check SKU conflicts with OTHER products owned by same seller
    conflict = db["product_variants"].find_one(
        {"seller_id": seller_id, "sku": {"$in": list(seen_skus)}, "product_id": {"$ne": product_id}}
    )
    if conflict:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Variant SKU '{conflict['sku']}' is already used by another product in your store.",
        )

    db["product_variants"].delete_many({"product_id": product_id, "seller_id": seller_id})
    if variant_docs:
        db["product_variants"].insert_many(variant_docs)

    sizes = list(dict.fromkeys(d["size"] for d in variant_docs))
    colors = list(dict.fromkeys(d["color"] for d in variant_docs))
    total_stock = sum(int(d["stock"]) for d in variant_docs)
    return sizes, colors, total_stock


def create_seller_product(
    db: Database,
    *,
    seller_profile: Dict[str, Any],
    payload: ProductCreateRequest,
) -> Dict[str, Any]:
    seller_id = seller_profile["seller_id"]
    store_id = seller_profile["store_id"]

    try:
        canonical_cat = canonicalize_gender_category(payload.gender, payload.category)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    vton_cat = resolve_vton_category(canonical_cat, payload.vton_category)
    garment_photo_type = resolve_garment_photo_type(payload.garment_photo_type)

    images_dicts = [img.model_dump() for img in payload.images if img.image_url]
    tryon_dict = (
        payload.tryon_image.model_dump()
        if payload.tryon_image and payload.tryon_image.image_url
        else (
            {"image_url": payload.garment_image, "public_id": None}
            if payload.garment_image
            else (images_dicts[0] if images_dicts else {"image_url": "", "public_id": None})
        )
    )
    if not images_dicts and tryon_dict.get("image_url"):
        images_dicts = [tryon_dict]
    if not images_dicts:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one product image is required.")

    prod_doc = new_product_document(
        seller_id=seller_id,
        store_id=store_id,
        name=payload.name,
        description=payload.description,
        brand=payload.brand,
        gender=payload.gender,
        category=canonical_cat,
        subcategory=payload.subcategory,
        sku=payload.sku,
        regular_price=payload.regular_price,
        selling_price=payload.selling_price,
        material=payload.material,
        shipping_info=payload.shipping_info,
        images=images_dicts,
        tryon_image=tryon_dict,
        vton_category=vton_cat,
        garment_photo_type=garment_photo_type,
        tryon_enabled=payload.tryon_enabled,
        status=payload.status,
        size_chart=[row.model_dump() for row in payload.size_chart],
    )

    try:
        db["products"].insert_one(prod_doc)
        sizes, colors, total_stock = _sync_product_variants(
            db,
            product_id=prod_doc["id"],
            seller_id=seller_id,
            variants=payload.variants,
        )
        db["products"].update_one(
            {"id": prod_doc["id"]},
            {"$set": {"sizes": sizes, "colors": colors, "total_stock": total_stock, "stock": total_stock}},
        )
    except DuplicateKeyError as exc:
        db["products"].delete_one({"id": prod_doc["id"]})
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Product SKU '{prod_doc['sku']}' already exists in your store.",
        ) from exc
    except Exception:
        db["products"].delete_one({"id": prod_doc["id"]})
        db["product_variants"].delete_many({"product_id": prod_doc["id"]})
        raise

    return get_product_by_id(db, prod_doc["id"], include_inactive_for_seller=seller_id)


def update_seller_product(
    db: Database,
    *,
    seller_id: str,
    product_id: str,
    payload: ProductUpdateRequest,
    is_admin: bool = False,
) -> Dict[str, Any]:
    existing = db["products"].find_one({"id": product_id}, {"_id": 0})
    if not existing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    if not is_admin and existing.get("seller_id") != seller_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You do not own this product.")

    owner_seller_id = existing["seller_id"]
    update_data = payload.model_dump(exclude_unset=True)
    variants_input = update_data.pop("variants", None)

    new_gender = update_data.get("gender", existing["gender"])
    new_cat = update_data.get("category", existing["category"])
    if "gender" in update_data or "category" in update_data:
        try:
            update_data["category"] = canonicalize_gender_category(new_gender, new_cat)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if "vton_category" not in update_data:
            update_data["vton_category"] = resolve_vton_category(update_data["category"], None)

    reg_price = float(update_data.get("regular_price", existing["regular_price"]))
    sell_price = float(update_data.get("selling_price", existing["selling_price"]))
    if sell_price > reg_price:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Selling price cannot exceed regular price.")

    if "regular_price" in update_data or "selling_price" in update_data:
        update_data["price"] = round(reg_price, 2)
        update_data["discount_price"] = round(sell_price, 2) if sell_price < reg_price else None
        update_data["discount_percent"] = (
            round(max(0.0, (reg_price - sell_price) / reg_price * 100.0), 1) if sell_price < reg_price else 0.0
        )

    if "images" in update_data and update_data["images"] is not None:
        old_public_ids = {img.get("public_id") for img in existing.get("images", []) if img.get("public_id")}
        new_public_ids = {img.get("public_id") for img in update_data["images"] if img.get("public_id")}
        for removed_pid in old_public_ids - new_public_ids:
            if existing.get("tryon_image", {}).get("public_id") != removed_pid:
                cloudinary_service.delete_image(removed_pid)
        update_data["gallery_images"] = [img["image_url"] for img in update_data["images"] if img.get("image_url")]

    if "tryon_image" in update_data and update_data["tryon_image"] is not None:
        old_tryon_pid = (existing.get("tryon_image") or {}).get("public_id")
        new_tryon_pid = update_data["tryon_image"].get("public_id")
        if old_tryon_pid and old_tryon_pid != new_tryon_pid:
            still_in_gallery = any(
                img.get("public_id") == old_tryon_pid
                for img in update_data.get("images", existing.get("images", []))
            )
            if not still_in_gallery:
                cloudinary_service.delete_image(old_tryon_pid)
        update_data["garment_image"] = update_data["tryon_image"].get("image_url", "")

    if variants_input is not None:
        parsed_variants = [VariantInputSchema(**v) if isinstance(v, dict) else v for v in variants_input]
        sizes, colors, total_stock = _sync_product_variants(
            db,
            product_id=product_id,
            seller_id=owner_seller_id,
            variants=parsed_variants,
        )
        update_data["sizes"] = sizes
        update_data["colors"] = colors
        update_data["total_stock"] = total_stock
        update_data["stock"] = total_stock

    update_data["updated_at"] = datetime.now(timezone.utc)
    if "sku" in update_data and update_data["sku"]:
        update_data["sku"] = update_data["sku"].strip().upper()

    db["products"].update_one({"id": product_id}, {"$set": update_data})
    return get_product_by_id(db, product_id, include_inactive_for_seller=owner_seller_id, is_admin=is_admin)


def delete_seller_product(
    db: Database,
    *,
    seller_id: str,
    product_id: str,
    is_admin: bool = False,
) -> None:
    existing = db["products"].find_one({"id": product_id}, {"_id": 0})
    if not existing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    if not is_admin and existing.get("seller_id") != seller_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You do not own this product.")

    # Cleanup Cloudinary images
    public_ids = {img.get("public_id") for img in existing.get("images", []) if img.get("public_id")}
    if (existing.get("tryon_image") or {}).get("public_id"):
        public_ids.add(existing["tryon_image"]["public_id"])
    for pid in public_ids:
        cloudinary_service.delete_image(pid)

    db["product_variants"].delete_many({"product_id": product_id})
    db["products"].delete_one({"id": product_id})
