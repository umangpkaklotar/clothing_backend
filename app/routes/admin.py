"""Super Admin marketplace governance, seller approvals, moderation, and audit logs."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from pymongo import DESCENDING
from pymongo.database import Database

from app.core.permissions import get_current_admin
from app.core.security import get_db_dependency
from app.schemas.product import ProductResponse, ProductUpdateRequest
from app.schemas.seller import SellerModerationRequest, SellerProfileResponse
from app.services.audit_service import log_audit_event
from app.services.auth_service import sanitize_user
from app.services.brevo_service import brevo_service
from app.services.product_service import delete_seller_product, _hydrate_products, update_seller_product
from app.templates.emails import render_seller_decision_email

router = APIRouter(prefix="/api/admin", tags=["Admin"])


class PlatformSettingsUpdate(BaseModel):
    low_stock_threshold: Optional[int] = None
    default_shipping_fee: Optional[float] = None
    free_shipping_threshold: Optional[float] = None
    enable_email_notifications: Optional[bool] = None


class CategoryToggleRequest(BaseModel):
    active: bool


@router.get("/dashboard")
def admin_dashboard(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    total_customers = db["users"].count_documents({"role": "customer"})
    total_sellers = db["seller_profiles"].count_documents({})
    pending_sellers = db["seller_profiles"].count_documents({"status": "pending"})
    active_sellers = db["seller_profiles"].count_documents({"status": "approved"})
    suspended_sellers = db["seller_profiles"].count_documents({"status": "suspended"})
    rejected_sellers = db["seller_profiles"].count_documents({"status": "rejected"})
    total_products = db["products"].count_documents({})
    total_orders = db["orders"].count_documents({})

    orders = list(db["orders"].find({}, {"total_amount": 1, "order_status": 1, "created_at": 1, "_id": 0}))
    total_gmv = sum(
        float(o.get("total_amount", 0.0))
        for o in orders
        if o.get("order_status") not in {"Cancelled", "Returned"}
    )

    return {
        "total_customers": total_customers,
        "total_sellers": total_sellers,
        "pending_sellers": pending_sellers,
        "active_sellers": active_sellers,
        "suspended_sellers": suspended_sellers,
        "rejected_sellers": rejected_sellers,
        "total_products": total_products,
        "total_orders": total_orders,
        "total_gmv": round(total_gmv, 2),
    }


@router.get("/customers")
def admin_list_customers(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    users = list(db["users"].find({"role": "customer"}, {"_id": 0}).sort("created_at", DESCENDING).limit(200))
    return [sanitize_user(u) for u in users]


@router.put("/customers/{user_id}/toggle-active")
def admin_toggle_customer_active(
    user_id: str,
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    user = db["users"].find_one({"id": user_id, "role": "customer"}, {"_id": 0})
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")
    new_active = not user.get("is_active", True)
    db["users"].update_one(
        {"id": user_id},
        {"$set": {"is_active": new_active, "updated_at": datetime.now(timezone.utc)}},
    )
    log_audit_event(
        db,
        actor_id=admin["id"],
        actor_email=admin["email"],
        actor_role="admin",
        action="toggle_customer_active",
        target_type="user",
        target_id=user_id,
        details={"is_active": new_active},
    )
    updated = db["users"].find_one({"id": user_id}, {"_id": 0})
    return sanitize_user(updated)  # type: ignore[arg-type]


@router.get("/sellers", response_model=List[SellerProfileResponse])
def admin_list_sellers(
    status_filter: Optional[str] = Query(None, alias="status"),
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    query: Dict[str, Any] = {}
    if status_filter and status_filter != "all":
        query["status"] = status_filter
    return list(db["seller_profiles"].find(query, {"_id": 0}).sort("created_at", DESCENDING))


def _moderate_seller(
    db: Database,
    *,
    admin: Dict[str, Any],
    seller_or_user_id: str,
    new_status: str,
    reason: str,
) -> Dict[str, Any]:
    profile = db["seller_profiles"].find_one(
        {"$or": [{"seller_id": seller_or_user_id}, {"user_id": seller_or_user_id}, {"store_id": seller_or_user_id}]},
        {"_id": 0},
    )
    if not profile:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Seller application not found.")

    now = datetime.now(timezone.utc)
    updates: Dict[str, Any] = {
        "status": new_status,
        "status_reason": reason.strip() or None,
        "updated_at": now,
    }
    if new_status == "approved":
        updates["approved_by"] = admin["id"]
        updates["approved_at"] = now

    db["seller_profiles"].update_one({"seller_id": profile["seller_id"]}, {"$set": updates})

    if new_status == "suspended":
        db["products"].update_many(
            {"seller_id": profile["seller_id"], "status": "active"},
            {"$set": {"status": "inactive", "updated_at": now}},
        )

    log_audit_event(
        db,
        actor_id=admin["id"],
        actor_email=admin["email"],
        actor_role="admin",
        action=f"seller_{new_status}",
        target_type="seller_profile",
        target_id=profile["seller_id"],
        details={"store_name": profile["store_name"], "reason": reason},
    )

    if profile.get("email"):
        brevo_service.send_email(
            to_email=profile["email"],
            to_name=profile.get("owner_name", profile["store_name"]),
            subject=f"Seller Store {new_status.title()}: {profile['store_name']}",
            html_content=render_seller_decision_email(
                profile["store_name"],
                approved=(new_status == "approved"),
                reason=reason,
            ),
            user_id=profile.get("user_id"),
            category=f"seller_{new_status}",
        )

    return db["seller_profiles"].find_one({"seller_id": profile["seller_id"]}, {"_id": 0})  # type: ignore[return-value]


@router.put("/sellers/{seller_id}/approve", response_model=SellerProfileResponse)
def admin_approve_seller(
    seller_id: str,
    payload: SellerModerationRequest = SellerModerationRequest(),
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return _moderate_seller(db, admin=admin, seller_or_user_id=seller_id, new_status="approved", reason=payload.reason or "")


@router.put("/sellers/{seller_id}/reject", response_model=SellerProfileResponse)
def admin_reject_seller(
    seller_id: str,
    payload: SellerModerationRequest = SellerModerationRequest(),
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return _moderate_seller(db, admin=admin, seller_or_user_id=seller_id, new_status="rejected", reason=payload.reason or "")


@router.put("/sellers/{seller_id}/suspend", response_model=SellerProfileResponse)
def admin_suspend_seller(
    seller_id: str,
    payload: SellerModerationRequest = SellerModerationRequest(),
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return _moderate_seller(db, admin=admin, seller_or_user_id=seller_id, new_status="suspended", reason=payload.reason or "")


@router.get("/products", response_model=List[ProductResponse])
def admin_list_all_products(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    raw = list(db["products"].find({}, {"_id": 0}).sort("created_at", DESCENDING).limit(250))
    return _hydrate_products(db, raw)


@router.put("/products/{product_id}", response_model=ProductResponse)
def admin_moderate_product(
    product_id: str,
    payload: ProductUpdateRequest,
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    updated = update_seller_product(db, seller_id=admin["id"], product_id=product_id, payload=payload, is_admin=True)
    log_audit_event(
        db,
        actor_id=admin["id"],
        actor_email=admin["email"],
        actor_role="admin",
        action="admin_update_product",
        target_type="product",
        target_id=product_id,
        details=payload.model_dump(exclude_unset=True),
    )
    return updated


@router.delete("/products/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def admin_delete_product(
    product_id: str,
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> None:
    delete_seller_product(db, seller_id=admin["id"], product_id=product_id, is_admin=True)
    log_audit_event(
        db,
        actor_id=admin["id"],
        actor_email=admin["email"],
        actor_role="admin",
        action="admin_delete_product",
        target_type="product",
        target_id=product_id,
    )


@router.get("/categories")
def admin_list_categories(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    return list(db["categories"].find({}, {"_id": 0}))


@router.put("/categories/{slug}")
def admin_toggle_category(
    slug: str,
    payload: CategoryToggleRequest,
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    res = db["categories"].update_one(
        {"slug": slug},
        {"$set": {"active": payload.active, "updated_at": datetime.now(timezone.utc)}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Category not found.")
    log_audit_event(
        db,
        actor_id=admin["id"],
        actor_email=admin["email"],
        actor_role="admin",
        action="toggle_category",
        target_type="category",
        target_id=slug,
        details={"active": payload.active},
    )
    return db["categories"].find_one({"slug": slug}, {"_id": 0})  # type: ignore[return-value]


@router.get("/orders")
def admin_list_orders(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    orders = list(db["orders"].find({}, {"_id": 0}).sort("created_at", DESCENDING).limit(200))
    order_ids = [o["id"] for o in orders]
    subs = list(db["seller_orders"].find({"order_id": {"$in": order_ids}}, {"_id": 0}))
    by_order: Dict[str, List[Dict[str, Any]]] = {}
    for s in subs:
        by_order.setdefault(s["order_id"], []).append(s)
    for o in orders:
        o["sub_orders"] = by_order.get(o["id"], [])
    return orders


@router.get("/audit-logs")
def admin_audit_logs(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    return list(db["audit_logs"].find({}, {"_id": 0}).sort("created_at", DESCENDING).limit(200))


@router.get("/settings")
def admin_get_settings(
    _admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    doc = db["platform_settings"].find_one({"key": "marketplace"}, {"_id": 0})
    return doc or {
        "key": "marketplace",
        "low_stock_threshold": 5,
        "default_shipping_fee": 15.0,
        "free_shipping_threshold": 200.0,
        "enable_email_notifications": True,
    }


@router.put("/settings")
def admin_update_settings(
    payload: PlatformSettingsUpdate,
    admin: Dict[str, Any] = Depends(get_current_admin),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    updates = payload.model_dump(exclude_unset=True)
    updates["key"] = "marketplace"
    updates["updated_at"] = datetime.now(timezone.utc)
    db["platform_settings"].update_one({"key": "marketplace"}, {"$set": updates}, upsert=True)
    log_audit_event(
        db,
        actor_id=admin["id"],
        actor_email=admin["email"],
        actor_role="admin",
        action="update_platform_settings",
        target_type="platform_settings",
        target_id="marketplace",
        details=updates,
    )
    return db["platform_settings"].find_one({"key": "marketplace"}, {"_id": 0})  # type: ignore[return-value]
