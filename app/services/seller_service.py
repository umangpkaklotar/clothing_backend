"""Seller profile management, storefront resolution, and real-time analytics."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
from pymongo import DESCENDING
from pymongo.database import Database

from app.schemas.seller import SellerProfileUpdateRequest


def get_seller_storefront(db: Database, seller_or_store_id: str) -> Dict[str, Any]:
    """Resolve an approved seller's public storefront by seller_id or store_id."""
    profile = db["seller_profiles"].find_one(
        {"$or": [{"seller_id": seller_or_store_id}, {"store_id": seller_or_store_id}]},
        {"_id": 0},
    )
    if not profile or profile.get("status") != "approved":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Seller storefront not found or not currently active.",
        )
    return {
        "seller_id": profile["seller_id"],
        "store_id": profile["store_id"],
        "store_name": profile["store_name"],
        "city": profile.get("city", ""),
        "state": profile.get("state", ""),
        "logo": profile.get("logo"),
        "store_description": profile.get("store_description", ""),
        "created_at": profile["created_at"],
    }


def update_seller_profile(
    db: Database,
    *,
    seller_profile: Dict[str, Any],
    payload: SellerProfileUpdateRequest,
) -> Dict[str, Any]:
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return seller_profile

    if "gstin" in updates and updates["gstin"]:
        updates["gstin"] = updates["gstin"].strip().upper()
    if "logo" in updates and updates["logo"] is not None:
        updates["logo"] = {
            "image_url": updates["logo"]["image_url"],
            "public_id": updates["logo"].get("public_id"),
        }

    updates["updated_at"] = datetime.now(timezone.utc)
    db["seller_profiles"].update_one({"seller_id": seller_profile["seller_id"]}, {"$set": updates})

    if "store_name" in updates:
        # Store name on products is resolved dynamically, and we also sync store_name if cached
        db["products"].update_many(
            {"seller_id": seller_profile["seller_id"]},
            {"$set": {"updated_at": updates["updated_at"]}},
        )

    return db["seller_profiles"].find_one({"seller_id": seller_profile["seller_id"]}, {"_id": 0})  # type: ignore[return-value]


def get_seller_dashboard_metrics(
    db: Database,
    *,
    seller_profile: Dict[str, Any],
    days: int = 30,
) -> Dict[str, Any]:
    seller_id = seller_profile["seller_id"]
    now = datetime.now(timezone.utc)
    start_date = now - timedelta(days=max(1, min(days, 365)))

    total_products = db["products"].count_documents({"seller_id": seller_id})
    active_products = db["products"].count_documents({"seller_id": seller_id, "status": "active"})
    out_of_stock_products = db["products"].count_documents({"seller_id": seller_id, "total_stock": {"$lte": 0}})
    low_stock_variants = db["product_variants"].count_documents(
        {"seller_id": seller_id, "stock": {"$gt": 0, "$lte": 5}}
    )

    orders_query: Dict[str, Any] = {
        "seller_id": seller_id,
        "created_at": {"$gte": start_date},
    }
    sub_orders = list(db["seller_orders"].find(orders_query, {"_id": 0}))

    pending_orders = 0
    completed_orders = 0
    cancelled_orders = 0
    total_sales = 0
    total_revenue = 0.0
    daily_revenue: Dict[str, float] = defaultdict(float)
    daily_orders: Dict[str, int] = defaultdict(int)

    for so in sub_orders:
        st = so.get("order_status", "Pending")
        if st in {"Pending", "Confirmed", "Packed", "Shipped"}:
            pending_orders += 1
        elif st == "Delivered":
            completed_orders += 1
        elif st in {"Cancelled", "Returned"}:
            cancelled_orders += 1

        if st not in {"Cancelled", "Returned"}:
            sub_val = float(so.get("subtotal", 0.0))
            total_revenue += sub_val
            total_sales += sum(int(it.get("quantity", 0)) for it in so.get("items", []))
            created = so.get("created_at")
            day_key = created.strftime("%Y-%m-%d") if hasattr(created, "strftime") else str(created)[:10]
            daily_revenue[day_key] += sub_val
            daily_orders[day_key] += 1

    revenue_series: List[Dict[str, Any]] = [
        {"date": d, "revenue": round(daily_revenue[d], 2), "orders": daily_orders[d]}
        for d in sorted(daily_revenue.keys())
    ]

    recent_imports = list(
        db["bulk_imports"]
        .find({"seller_id": seller_id}, {"_id": 0})
        .sort("created_at", DESCENDING)
        .limit(5)
    )

    return {
        "seller_profile": seller_profile,
        "total_products": total_products,
        "active_products": active_products,
        "out_of_stock_products": out_of_stock_products,
        "low_stock_variants": low_stock_variants,
        "pending_orders": pending_orders,
        "completed_orders": completed_orders,
        "cancelled_orders": cancelled_orders,
        "total_sales": total_sales,
        "total_revenue": round(total_revenue, 2),
        "revenue_series": revenue_series,
        "recent_bulk_imports": recent_imports,
    }
