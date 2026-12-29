"""Public marketplace product catalog, category metadata, and seller storefront endpoints."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from pymongo.database import Database

from app.core.security import get_db_dependency
from app.schemas.product import ProductListResponse, ProductResponse
from app.services.product_service import get_product_by_id, list_public_products
from app.services.seller_service import get_seller_storefront

router = APIRouter(tags=["Marketplace Catalog"])


@router.get("/api/products", response_model=ProductListResponse)
def get_products(
    gender: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    vton_category: Optional[str] = Query(None),
    seller_id: Optional[str] = Query(None),
    size: Optional[str] = Query(None),
    color: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    featured: Optional[bool] = Query(None),
    trending: Optional[bool] = Query(None),
    new_arrival: Optional[bool] = Query(None),
    min_price: Optional[float] = Query(None, ge=0),
    max_price: Optional[float] = Query(None, ge=0),
    sort_by: str = Query("newest"),
    page: int = Query(1, ge=1),
    limit: int = Query(24, ge=1, le=100),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    items, total = list_public_products(
        db,
        gender=gender,
        category=category,
        vton_category=vton_category,
        seller_id=seller_id,
        size=size,
        color=color,
        search=search,
        featured=featured,
        trending=trending,
        new_arrival=new_arrival,
        min_price=min_price,
        max_price=max_price,
        sort_by=sort_by,
        page=page,
        limit=limit,
    )
    return {"items": items, "total": total, "page": page, "limit": limit}


@router.get("/api/products/{product_id}", response_model=ProductResponse)
def get_product(product_id: str, db: Database = Depends(get_db_dependency)) -> Dict[str, Any]:
    return get_product_by_id(db, product_id)


@router.get("/api/stores/{seller_id}")
def get_storefront(
    seller_id: str,
    page: int = Query(1, ge=1),
    limit: int = Query(24, ge=1, le=100),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    store = get_seller_storefront(db, seller_id)
    items, total = list_public_products(db, seller_id=store["seller_id"], page=page, limit=limit)
    return {
        "store": store,
        "products": items,
        "total": total,
        "page": page,
        "limit": limit,
    }


@router.get("/api/categories")
def get_categories(
    gender: Optional[str] = Query(None),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    from app.utils.validators import ALLOWED_GENDERS, normalize_gender

    query: Dict[str, Any] = {"active": True}
    if gender and gender.strip().lower() != "all":
        try:
            g_norm = normalize_gender(gender)
        except ValueError:
            g_norm = gender.strip().lower()
        if g_norm == "kids":
            query["gender"] = {"$in": ["kids", "boys", "girls"]}
        elif g_norm in ALLOWED_GENDERS:
            query["gender"] = g_norm
    return list(db["categories"].find(query, {"_id": 0}))
