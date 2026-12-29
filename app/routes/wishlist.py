"""Wishlist endpoints."""

from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from pymongo.database import Database

from app.core.security import get_current_user, get_db_dependency
from app.schemas.order import WishlistAddRequest
from app.schemas.product import ProductResponse
from app.services.product_service import get_product_by_id

router = APIRouter(prefix="/api/wishlist", tags=["Wishlist"])


def _get_wishlist_products(db: Database, user_id: str) -> List[Dict[str, Any]]:
    doc = db["wishlists"].find_one({"user_id": user_id}) or {"product_ids": []}
    product_ids = doc.get("product_ids", [])
    if not product_ids:
        return []
    products = list(db["products"].find({"id": {"$in": product_ids}}, {"_id": 0}))
    by_id = {p["id"]: p for p in products}
    return [by_id[pid] for pid in product_ids if pid in by_id]


@router.get("", response_model=List[ProductResponse])
def get_wishlist(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    return _get_wishlist_products(db, current_user["id"])


@router.post("/add", response_model=List[ProductResponse])
def add_to_wishlist(
    payload: WishlistAddRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    get_product_by_id(db, payload.product_id)
    user_id = current_user["id"]
    now = datetime.now(timezone.utc)
    db["wishlists"].update_one(
        {"user_id": user_id},
        {
            "$set": {"user_id": user_id, "updated_at": now},
            "$addToSet": {"product_ids": payload.product_id},
        },
        upsert=True,
    )
    return _get_wishlist_products(db, user_id)


@router.delete("/{product_id}", response_model=List[ProductResponse])
def remove_from_wishlist(
    product_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    user_id = current_user["id"]
    db["wishlists"].update_one(
        {"user_id": user_id},
        {
            "$pull": {"product_ids": product_id},
            "$set": {"updated_at": datetime.now(timezone.utc)},
        },
    )
    return _get_wishlist_products(db, user_id)
