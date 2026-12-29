"""Multi-vendor customer order checkout, tracking, and delivery address endpoints."""

from datetime import datetime, timezone
from typing import Any, Dict, List
import uuid

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pymongo import DESCENDING
from pymongo.database import Database

from app.core.security import get_current_user, get_db_dependency
from app.schemas.order import (
    AddressCreateRequest,
    AddressResponse,
    OrderCreateRequest,
    OrderResponse,
)
from app.services.document_service import generate_customer_invoice_pdf
from app.services.order_service import (
    create_multi_vendor_order,
    get_customer_order,
    list_customer_orders,
)

router = APIRouter(tags=["Orders & Addresses"])


@router.post("/api/orders", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
def create_order(
    payload: OrderCreateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return create_multi_vendor_order(db, user=current_user, payload=payload)


@router.get("/api/orders", response_model=List[OrderResponse])
def get_orders(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    return list_customer_orders(db, current_user["id"])


@router.get("/api/orders/{order_id}", response_model=OrderResponse)
def get_order_by_id(
    order_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return get_customer_order(db, order_id, current_user)


@router.get("/api/orders/{order_id}/invoice")
def download_order_invoice(
    order_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Response:
    order = get_customer_order(db, order_id, current_user)
    pdf_bytes = generate_customer_invoice_pdf(order, order.get("sub_orders", []))
    filename = f"invoice-{order.get('order_number', order_id)}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/api/addresses", response_model=List[AddressResponse])
def list_addresses(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    return list(
        db["addresses"].find({"user_id": current_user["id"]}, {"_id": 0}).sort("created_at", DESCENDING)
    )


@router.post("/api/addresses", response_model=AddressResponse, status_code=status.HTTP_201_CREATED)
def create_address(
    payload: AddressCreateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    user_id = current_user["id"]
    now = datetime.now(timezone.utc)
    if payload.is_default:
        db["addresses"].update_many({"user_id": user_id}, {"$set": {"is_default": False}})
    doc = {
        "id": str(uuid.uuid4()),
        "user_id": user_id,
        **payload.model_dump(),
        "created_at": now,
    }
    db["addresses"].insert_one(doc)
    doc.pop("_id", None)
    return doc


@router.delete("/api/addresses/{address_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_address(
    address_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> None:
    res = db["addresses"].delete_one({"id": address_id, "user_id": current_user["id"]})
    if res.deleted_count == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Address not found.")
