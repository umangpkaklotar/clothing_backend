"""Shopping cart endpoints with variant-level stock enforcement."""

from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status
from pymongo.database import Database

from app.core.security import get_current_user, get_db_dependency
from app.schemas.order import CartAddRequest, CartResponse, CartUpdateRequest
from app.services.order_service import add_item_to_cart, build_cart_response

router = APIRouter(prefix="/api/cart", tags=["Cart"])


@router.get("", response_model=CartResponse)
def get_cart(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return build_cart_response(db, current_user["id"])


@router.post("/add", response_model=CartResponse)
def add_to_cart(
    payload: CartAddRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return add_item_to_cart(
        db,
        user_id=current_user["id"],
        product_id=payload.product_id,
        variant_id=payload.variant_id,
        size=payload.size,
        color=payload.color,
        quantity=payload.quantity,
    )


@router.put("/{item_id}", response_model=CartResponse)
def update_cart_item(
    item_id: str,
    payload: CartUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    user_id = current_user["id"]
    cart_doc = db["carts"].find_one({"user_id": user_id})
    if not cart_doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Cart not found.")

    items: List[Dict[str, Any]] = list(cart_doc.get("items", []))
    target = None
    for item in items:
        if item["item_id"] == item_id:
            target = item
            break

    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Cart item not found.")

    variant = None
    if target.get("variant_id"):
        variant = db["product_variants"].find_one({"id": target["variant_id"]}, {"_id": 0})
    if variant and payload.quantity > int(variant.get("stock", 0)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only {variant.get('stock', 0)} in stock for size {variant['size']}.",
        )

    target["quantity"] = payload.quantity
    if payload.size is not None:
        target["size"] = payload.size
    if payload.color is not None:
        target["color"] = payload.color

    db["carts"].update_one(
        {"user_id": user_id},
        {"$set": {"items": items, "updated_at": datetime.now(timezone.utc)}},
    )
    return build_cart_response(db, user_id)


@router.delete("/{item_id}", response_model=CartResponse)
def delete_cart_item(
    item_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    user_id = current_user["id"]
    cart_doc = db["carts"].find_one({"user_id": user_id})
    if not cart_doc:
        return build_cart_response(db, user_id)

    items = [item for item in cart_doc.get("items", []) if item["item_id"] != item_id]
    db["carts"].update_one(
        {"user_id": user_id},
        {"$set": {"items": items, "updated_at": datetime.now(timezone.utc)}},
    )
    return build_cart_response(db, user_id)


@router.delete("", response_model=CartResponse)
def clear_cart(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    user_id = current_user["id"]
    db["carts"].update_one(
        {"user_id": user_id},
        {"$set": {"items": [], "updated_at": datetime.now(timezone.utc)}},
        upsert=True,
    )
    return build_cart_response(db, user_id)
