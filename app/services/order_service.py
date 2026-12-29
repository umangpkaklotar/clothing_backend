"""Multi-vendor cart hydration, atomic stock decrement, sub-order splitting, and order tracking."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
import uuid

from fastapi import HTTPException, status
from pymongo import DESCENDING, ReturnDocument
from pymongo.database import Database

from app.models.order import new_order_document, new_seller_order_document
from app.schemas.order import (
    OrderCreateRequest,
    SellerOrderConfirmRequest,
    SellerOrderStatusUpdateRequest,
)
from app.services.brevo_service import brevo_service
from app.templates.emails import render_low_stock_email, render_order_email
from app.utils.validators import ORDER_STATUSES

LOW_STOCK_THRESHOLD = 5


def build_cart_response(db: Database, user_id: str) -> Dict[str, Any]:
    cart_doc = db["carts"].find_one({"user_id": user_id}) or {"items": []}
    raw_items: List[Dict[str, Any]] = cart_doc.get("items", [])

    hydrated_items: List[Dict[str, Any]] = []
    subtotal = 0.0
    total_items = 0

    for item in raw_items:
        product = db["products"].find_one({"id": item["product_id"], "status": "active"}, {"_id": 0})
        if not product:
            continue
        seller = db["seller_profiles"].find_one(
            {"seller_id": product.get("seller_id"), "status": "approved"},
            {"_id": 0},
        )
        if not seller:
            continue

        variant = None
        if item.get("variant_id"):
            variant = db["product_variants"].find_one({"id": item["variant_id"]}, {"_id": 0})
        if not variant:
            variant = db["product_variants"].find_one(
                {
                    "product_id": product["id"],
                    "size": item.get("size"),
                    "color": item.get("color"),
                },
                {"_id": 0},
            )
        if not variant:
            continue

        unit_price = float(product.get("selling_price") or product.get("discount_price") or product["price"])
        qty = int(item.get("quantity", 1))
        subtotal += unit_price * qty
        total_items += qty
        gallery = product.get("gallery_images") or []
        image = gallery[0] if gallery else product.get("garment_image", "")

        hydrated_items.append(
            {
                "item_id": item["item_id"],
                "product_id": product["id"],
                "variant_id": variant["id"],
                "seller_id": seller["seller_id"],
                "store_id": seller["store_id"],
                "store_name": seller["store_name"],
                "name": product["name"],
                "sku": variant.get("sku", product.get("sku", "")),
                "price": float(product.get("regular_price", product["price"])),
                "discount_price": product.get("discount_price"),
                "unit_price": round(unit_price, 2),
                "size": variant["size"],
                "color": variant["color"],
                "quantity": qty,
                "image": image,
                "vton_category": product.get("vton_category", "tops"),
                "stock": int(variant.get("stock", 0)),
            }
        )

    return {
        "items": hydrated_items,
        "subtotal": round(subtotal, 2),
        "total_items": total_items,
    }


def add_item_to_cart(
    db: Database,
    *,
    user_id: str,
    product_id: str,
    size: str,
    color: str,
    quantity: int,
    variant_id: str | None = None,
) -> Dict[str, Any]:
    product = db["products"].find_one({"id": product_id, "status": "active"}, {"_id": 0})
    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found or inactive.")

    seller = db["seller_profiles"].find_one({"seller_id": product["seller_id"], "status": "approved"}, {"_id": 0})
    if not seller:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Seller store is not currently active.")

    if variant_id:
        variant = db["product_variants"].find_one({"id": variant_id, "product_id": product_id}, {"_id": 0})
    else:
        variant = db["product_variants"].find_one(
            {"product_id": product_id, "size": size.strip(), "color": color.strip()},
            {"_id": 0},
        )
        if not variant and color == "Default":
            variant = db["product_variants"].find_one({"product_id": product_id, "size": size.strip()}, {"_id": 0})

    if not variant:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Selected size '{size}' / color '{color}' is not available.",
        )

    if int(variant.get("stock", 0)) < quantity:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only {variant.get('stock', 0)} item(s) left in stock for size {variant['size']}.",
        )

    now = datetime.now(timezone.utc)
    cart_doc = db["carts"].find_one({"user_id": user_id})
    items: List[Dict[str, Any]] = list(cart_doc.get("items", [])) if cart_doc else []

    matched = False
    for it in items:
        if it.get("variant_id") == variant["id"] or (
            it["product_id"] == product_id
            and it.get("size") == variant["size"]
            and it.get("color") == variant["color"]
        ):
            new_qty = int(it.get("quantity", 1)) + quantity
            if new_qty > int(variant.get("stock", 0)):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Cannot add {quantity} more; only {variant.get('stock', 0)} in stock.",
                )
            it["quantity"] = min(20, new_qty)
            it["variant_id"] = variant["id"]
            matched = True
            break

    if not matched:
        items.append(
            {
                "item_id": str(uuid.uuid4()),
                "product_id": product_id,
                "variant_id": variant["id"],
                "size": variant["size"],
                "color": variant["color"],
                "quantity": quantity,
            }
        )

    db["carts"].update_one(
        {"user_id": user_id},
        {"$set": {"user_id": user_id, "items": items, "updated_at": now}},
        upsert=True,
    )
    return build_cart_response(db, user_id)


def _recompute_product_total_stock(db: Database, product_id: str) -> int:
    variants = list(db["product_variants"].find({"product_id": product_id}, {"stock": 1, "_id": 0}))
    total = sum(int(v.get("stock", 0)) for v in variants)
    db["products"].update_one(
        {"id": product_id},
        {"$set": {"total_stock": total, "stock": total, "updated_at": datetime.now(timezone.utc)}},
    )
    return total


def create_multi_vendor_order(
    db: Database,
    *,
    user: Dict[str, Any],
    payload: OrderCreateRequest,
) -> Dict[str, Any]:
    """Create one customer order and split seller sub-orders with atomic variant stock decrement."""
    user_id = user["id"]
    cart = build_cart_response(db, user_id)
    if not cart["items"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Your shopping bag is empty.")

    now = datetime.now(timezone.utc)
    decremented: List[Tuple[str, str, int, Dict[str, Any]]] = []
    order_items: List[Dict[str, Any]] = []
    subtotal = 0.0

    try:
        for item in cart["items"]:
            qty = int(item["quantity"])
            updated_variant = db["product_variants"].find_one_and_update(
                {"id": item["variant_id"], "stock": {"$gte": qty}},
                {"$inc": {"stock": -qty}, "$set": {"updated_at": now}},
                return_document=ReturnDocument.AFTER,
            )
            if not updated_variant:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Insufficient stock for '{item['name']}' (Size {item['size']} / {item['color']}).",
                )
            decremented.append((item["variant_id"], item["product_id"], qty, updated_variant))

            line_total = round(float(item["unit_price"]) * qty, 2)
            subtotal += line_total
            order_items.append(
                {
                    "product_id": item["product_id"],
                    "variant_id": item["variant_id"],
                    "seller_id": item["seller_id"],
                    "store_id": item["store_id"],
                    "store_name": item["store_name"],
                    "sku": item["sku"],
                    "name": item["name"],
                    "size": item["size"],
                    "color": item["color"],
                    "quantity": qty,
                    "unit_price": float(item["unit_price"]),
                    "line_total": line_total,
                    "image": item["image"],
                }
            )
    except Exception:
        # Compensating rollback on any stock failure
        for var_id, _, qty, _ in decremented:
            db["product_variants"].update_one(
                {"id": var_id},
                {"$inc": {"stock": qty}, "$set": {"updated_at": datetime.now(timezone.utc)}},
            )
        raise

    touched_products = {pid for _, pid, _, _ in decremented}
    for pid in touched_products:
        _recompute_product_total_stock(db, pid)

    shipping_fee = 0.0 if subtotal >= 200.0 else 15.0
    total_amount = round(subtotal + shipping_fee, 2)
    shipping_dict = payload.shipping_address.model_dump()

    order_doc = new_order_document(
        user_id=user_id,
        items=order_items,
        shipping_address=shipping_dict,
        subtotal=subtotal,
        shipping_fee=shipping_fee,
        total_amount=total_amount,
        payment_mode=payload.payment_mode,
        notes=payload.notes or "",
    )
    db["orders"].insert_one(order_doc)
    order_doc.pop("_id", None)

    # Split into seller-specific sub-orders
    grouped_by_seller: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for oi in order_items:
        grouped_by_seller[oi["seller_id"]].append(oi)

    sub_orders: List[Dict[str, Any]] = []
    for seller_id, s_items in grouped_by_seller.items():
        seller_profile = db["seller_profiles"].find_one({"seller_id": seller_id}, {"_id": 0}) or {}
        sub_total = sum(float(it["line_total"]) for it in s_items)
        sub_doc = new_seller_order_document(
            order_id=order_doc["id"],
            order_number=order_doc["order_number"],
            seller_id=seller_id,
            store_id=seller_profile.get("store_id", s_items[0]["store_id"]),
            store_name=seller_profile.get("store_name", s_items[0]["store_name"]),
            customer_id=user_id,
            items=s_items,
            shipping_address=shipping_dict,
            subtotal=sub_total,
            payment_mode=payload.payment_mode,
        )
        db["seller_orders"].insert_one(sub_doc)
        sub_doc.pop("_id", None)
        sub_orders.append(sub_doc)

        # Notify seller via Brevo
        if seller_profile.get("email"):
            brevo_service.send_email(
                to_email=seller_profile["email"],
                to_name=seller_profile.get("store_name", ""),
                subject=f"New Marketplace Order {sub_doc['sub_order_number']}",
                html_content=render_order_email(
                    seller_profile.get("store_name", "Seller"),
                    sub_doc["sub_order_number"],
                    s_items,
                    sub_total,
                    "Pending",
                    heading="New Order Received",
                ),
                user_id=seller_profile.get("user_id"),
                category="seller_new_order",
            )

    # Low-stock notifications
    for _, pid, _, updated_var in decremented:
        rem = int(updated_var.get("stock", 0))
        if rem <= LOW_STOCK_THRESHOLD:
            prod = db["products"].find_one({"id": pid}, {"_id": 0}) or {}
            sp = db["seller_profiles"].find_one({"seller_id": prod.get("seller_id")}, {"_id": 0}) or {}
            if sp.get("email"):
                brevo_service.send_email(
                    to_email=sp["email"],
                    to_name=sp.get("store_name", ""),
                    subject=f"Low Stock Alert: {updated_var.get('sku', prod.get('name', ''))}",
                    html_content=render_low_stock_email(
                        sp.get("store_name", "Store"),
                        prod.get("name", "Product"),
                        updated_var.get("sku", ""),
                        rem,
                    ),
                    user_id=sp.get("user_id"),
                    category="low_stock_alert",
                )

    # Customer confirmation email
    brevo_service.send_email(
        to_email=user["email"],
        to_name=user.get("full_name", ""),
        subject=f"Order Confirmed: {order_doc['order_number']}",
        html_content=render_order_email(
            user.get("full_name", "Customer"),
            order_doc["order_number"],
            order_items,
            total_amount,
            "Pending (Cash on Delivery / Demo)",
            heading="Order Confirmation",
        ),
        user_id=user_id,
        category="customer_order_confirmation",
    )

    # Clear cart
    db["carts"].update_one({"user_id": user_id}, {"$set": {"items": [], "updated_at": now}})

    order_doc["sub_orders"] = sub_orders
    return order_doc


def _ensure_tracking_defaults(sub: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure older sub-orders without tracking_events display a clean timeline."""
    if not sub.get("tracking_events"):
        sub["tracking_events"] = [
            {
                "status": sub.get("order_status", "Pending"),
                "location": sub.get("store_name", "Seller Store"),
                "message": f"Current order status: {sub.get('order_status', 'Pending')}.",
                "timestamp": sub.get("updated_at") or sub.get("created_at") or datetime.now(timezone.utc),
            }
        ]
    return sub


def list_customer_orders(db: Database, user_id: str) -> List[Dict[str, Any]]:
    orders = list(db["orders"].find({"user_id": user_id}, {"_id": 0}).sort("created_at", DESCENDING))
    order_ids = [o["id"] for o in orders]
    subs = [_ensure_tracking_defaults(s) for s in db["seller_orders"].find({"order_id": {"$in": order_ids}}, {"_id": 0})]
    subs_by_order: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in subs:
        subs_by_order[s["order_id"]].append(s)
    for o in orders:
        o["sub_orders"] = subs_by_order.get(o["id"], [])
    return orders


def get_customer_order(db: Database, order_id: str, user: Dict[str, Any]) -> Dict[str, Any]:
    order = db["orders"].find_one({"id": order_id}, {"_id": 0})
    if not order:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found.")
    if order["user_id"] != user["id"] and user.get("role") != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    order["sub_orders"] = [
        _ensure_tracking_defaults(s) for s in db["seller_orders"].find({"order_id": order_id}, {"_id": 0})
    ]
    return order


def list_seller_sub_orders(db: Database, seller_id: str, status_filter: str | None = None) -> List[Dict[str, Any]]:
    query: Dict[str, Any] = {"seller_id": seller_id}
    if status_filter and status_filter != "all":
        query["order_status"] = status_filter
    return [
        _ensure_tracking_defaults(s)
        for s in db["seller_orders"].find(query, {"_id": 0}).sort("created_at", DESCENDING)
    ]


def confirm_seller_sub_order(
    db: Database,
    *,
    seller_profile: Dict[str, Any],
    sub_order_id: str,
    payload: Optional[SellerOrderConfirmRequest] = None,
) -> Dict[str, Any]:
    """Accept & confirm an order, set 5-day delivery ETA, and email the customer."""
    req = SellerOrderStatusUpdateRequest(
        order_status="Confirmed",
        shipping_carrier=payload.shipping_carrier if payload else None,
        tracking_number=payload.tracking_number if payload else None,
    )
    return update_seller_sub_order_status(
        db,
        seller_id=seller_profile["seller_id"],
        sub_order_id=sub_order_id,
        payload=req,
        seller_profile=seller_profile,
    )


def update_seller_sub_order_status(
    db: Database,
    *,
    seller_id: str,
    sub_order_id: str,
    payload: SellerOrderStatusUpdateRequest,
    seller_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sub = db["seller_orders"].find_one({"id": sub_order_id}, {"_id": 0})
    if not sub:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Seller sub-order not found.")
    if sub.get("seller_id") != seller_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You cannot modify another seller's order.")
    if payload.order_status not in ORDER_STATUSES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported order status.")

    if seller_profile is None:
        seller_profile = db["seller_profiles"].find_one({"seller_id": seller_id}, {"_id": 0}) or {}

    now = datetime.now(timezone.utc)
    prev_status = sub.get("order_status", "Pending")
    new_status = payload.order_status

    # Restore variant inventory if cancelling a previously active order
    if new_status == "Cancelled" and prev_status not in {"Cancelled", "Returned"}:
        touched_products = set()
        for it in sub.get("items", []):
            if it.get("variant_id"):
                db["product_variants"].update_one(
                    {"id": it["variant_id"]},
                    {"$inc": {"stock": int(it.get("quantity", 0))}, "$set": {"updated_at": now}},
                )
                touched_products.add(it["product_id"])
        for pid in touched_products:
            _recompute_product_total_stock(db, pid)

    addr = sub.get("shipping_address") or {}
    dest_loc = ", ".join(p for p in [addr.get("city"), addr.get("state")] if p) or "your delivery address"
    seller_loc = ", ".join(
        p for p in [seller_profile.get("city"), seller_profile.get("state")] if p
    ) or sub.get("store_name", "Seller Store")

    carrier = (
        payload.shipping_carrier.strip()
        if payload.shipping_carrier is not None and payload.shipping_carrier.strip()
        else (sub.get("shipping_carrier") or "Atelier Express")
    )
    tracking_no = (
        payload.tracking_number.strip()
        if payload.tracking_number is not None and payload.tracking_number.strip()
        else (sub.get("tracking_number") or f"TRK-{uuid.uuid4().hex[:8].upper()}")
    )

    confirmed_at = sub.get("confirmed_at")
    est_delivery = sub.get("estimated_delivery_date")
    if new_status == "Confirmed" and not confirmed_at:
        confirmed_at = now
        est_delivery = now + timedelta(days=5)
    elif new_status in {"Packed", "Shipped", "Delivered"} and not est_delivery:
        confirmed_at = confirmed_at or now
        est_delivery = now + timedelta(days=5)

    est_str = est_delivery.strftime("%d %b %Y") if isinstance(est_delivery, datetime) else ""
    if new_status == "Confirmed":
        event_location = seller_loc
        event_msg = (
            f"Order confirmed by {sub.get('store_name', 'seller')}. "
            f"Estimated delivery within 5 days (by {est_str}) to {dest_loc}."
        )
    elif new_status == "Packed":
        event_location = f"{seller_loc} Dispatch Hub"
        event_msg = f"Package packed and shipping label ready ({carrier} #{tracking_no})."
    elif new_status == "Shipped":
        event_location = f"In Transit ({seller_loc} -> {dest_loc})"
        event_msg = f"Shipped via {carrier} (Tracking #{tracking_no}). On the way to {dest_loc}."
    elif new_status == "Delivered":
        event_location = dest_loc
        event_msg = f"Delivered to customer location ({dest_loc})."
    elif new_status == "Cancelled":
        event_location = seller_loc
        event_msg = "Order was cancelled and stock has been restored."
    else:
        event_location = dest_loc
        event_msg = f"Order status updated to {new_status}."

    if payload.location and payload.location.strip():
        event_location = payload.location.strip()

    existing_events = list(_ensure_tracking_defaults(dict(sub)).get("tracking_events", []))
    existing_events.append(
        {
            "status": new_status,
            "location": event_location,
            "message": event_msg,
            "timestamp": now,
        }
    )

    updates: Dict[str, Any] = {
        "order_status": new_status,
        "tracking_number": tracking_no,
        "shipping_carrier": carrier,
        "confirmed_at": confirmed_at,
        "estimated_delivery_date": est_delivery,
        "tracking_events": existing_events,
        "updated_at": now,
    }

    db["seller_orders"].update_one({"id": sub_order_id}, {"$set": updates})

    # Recompute parent order summary status & estimated delivery
    sibling_subs = list(db["seller_orders"].find({"order_id": sub["order_id"]}, {"order_status": 1, "_id": 0}))
    statuses = [s["order_status"] for s in sibling_subs]
    if statuses and all(st == statuses[0] for st in statuses):
        parent_status = statuses[0]
    elif "Shipped" in statuses:
        parent_status = "Partially Shipped"
    elif "Packed" in statuses or "Confirmed" in statuses:
        parent_status = "Processing"
    else:
        parent_status = new_status

    parent_updates: Dict[str, Any] = {"order_status": parent_status, "updated_at": now}
    if est_delivery:
        parent_updates["estimated_delivery_date"] = est_delivery
    db["orders"].update_one({"id": sub["order_id"]}, {"$set": parent_updates})

    customer = db["users"].find_one({"id": sub["customer_id"]}, {"_id": 0})
    if customer and customer.get("email"):
        if new_status == "Confirmed":
            subject = f"Order Confirmed! 5-Day Delivery ({sub['sub_order_number']})"
            heading = "Your Order Is Confirmed"
            delivery_msg = (
                f"Your order has been confirmed by {sub.get('store_name', 'the seller')} and will be "
                f"delivered to your location ({addr.get('address_line1', '')}, {dest_loc} {addr.get('postal_code', '')}) "
                f"within 5 days (estimated by {est_str})."
            )
        else:
            subject = f"Order Update ({sub['sub_order_number']}): {new_status}"
            heading = "Order Tracking Update"
            delivery_msg = f"{event_msg} (Location: {event_location})"

        brevo_service.send_email(
            to_email=customer["email"],
            to_name=customer.get("full_name", ""),
            subject=subject,
            html_content=render_order_email(
                customer.get("full_name", "Customer"),
                sub["sub_order_number"],
                sub.get("items", []),
                float(sub.get("subtotal", 0.0)),
                new_status,
                heading=heading,
                delivery_message=delivery_msg,
                tracking_number=tracking_no,
                shipping_carrier=carrier,
            ),
            user_id=customer["id"],
            category="order_status_update",
        )

    updated_doc = db["seller_orders"].find_one({"id": sub_order_id}, {"_id": 0})
    return _ensure_tracking_defaults(updated_doc)  # type: ignore[arg-type]
