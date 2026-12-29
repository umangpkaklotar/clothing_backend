"""MongoDB document builders for multi-vendor customer orders and seller sub-orders."""

from datetime import datetime, timezone
from typing import Any, Dict, List
import uuid


def new_order_document(
    *,
    user_id: str,
    items: List[Dict[str, Any]],
    shipping_address: Dict[str, Any],
    subtotal: float,
    shipping_fee: float,
    total_amount: float,
    payment_mode: str = "cod_demo",
    notes: str = "",
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "id": str(uuid.uuid4()),
        "order_number": f"ORD-{uuid.uuid4().hex[:8].upper()}",
        "user_id": user_id,
        "items": items,
        "shipping_address": shipping_address,
        "subtotal": round(float(subtotal), 2),
        "shipping_fee": round(float(shipping_fee), 2),
        "total_amount": round(float(total_amount), 2),
        "payment_mode": payment_mode,
        "payment_status": "Cash on Delivery (Demo)" if payment_mode == "cod_demo" else "Demo Confirmed",
        "order_status": "Pending",
        "estimated_delivery_date": None,
        "notes": notes.strip(),
        "created_at": now,
        "updated_at": now,
    }


def new_seller_order_document(
    *,
    order_id: str,
    order_number: str,
    seller_id: str,
    store_id: str,
    store_name: str,
    customer_id: str,
    items: List[Dict[str, Any]],
    shipping_address: Dict[str, Any],
    subtotal: float,
    payment_mode: str = "cod_demo",
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "id": str(uuid.uuid4()),
        "sub_order_number": f"SUB-{uuid.uuid4().hex[:8].upper()}",
        "order_id": order_id,
        "order_number": order_number,
        "seller_id": seller_id,
        "store_id": store_id,
        "store_name": store_name,
        "customer_id": customer_id,
        "items": items,
        "shipping_address": shipping_address,
        "subtotal": round(float(subtotal), 2),
        "payment_mode": payment_mode,
        "order_status": "Pending",
        "tracking_number": "",
        "shipping_carrier": "",
        "confirmed_at": None,
        "estimated_delivery_date": None,
        "tracking_events": [
            {
                "status": "Pending",
                "location": store_name,
                "message": "Order placed by customer. Waiting for seller confirmation.",
                "timestamp": now,
            }
        ],
        "created_at": now,
        "updated_at": now,
    }
