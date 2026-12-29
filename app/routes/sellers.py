"""Seller store management, product CRUD, inventory, and sub-order endpoints."""

from typing import Any, Dict, List, Optional, Tuple
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from pymongo.database import Database

from app.core.config import get_settings
from app.core.permissions import get_approved_seller, get_current_seller_with_profile
from app.core.security import get_db_dependency
from app.schemas.order import SellerOrderConfirmRequest, SellerOrderStatusUpdateRequest, SellerSubOrderResponse
from app.schemas.product import ProductCreateRequest, ProductResponse, ProductUpdateRequest
from app.schemas.seller import SellerDashboardResponse, SellerProfileResponse, SellerProfileUpdateRequest
from app.services.cloudinary_service import cloudinary_service
from app.services.document_service import generate_shipping_label_pdf
from app.services.order_service import confirm_seller_sub_order, list_seller_sub_orders, update_seller_sub_order_status
from app.services.product_service import (
    create_seller_product,
    delete_seller_product,
    get_product_by_id,
    list_seller_products,
    update_seller_product,
)
from app.services.seller_service import get_seller_dashboard_metrics, update_seller_profile

router = APIRouter(prefix="/api/seller", tags=["Seller"])


@router.get("/dashboard", response_model=SellerDashboardResponse)
def seller_dashboard(
    days: int = Query(30, ge=1, le=365),
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return get_seller_dashboard_metrics(db, seller_profile=profile, days=days)


@router.get("/profile", response_model=SellerProfileResponse)
def get_seller_profile_endpoint(
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return profile


@router.put("/profile", response_model=SellerProfileResponse)
def update_seller_profile_endpoint(
    payload: SellerProfileUpdateRequest,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return update_seller_profile(db, seller_profile=profile, payload=payload)


@router.post("/upload-image")
async def seller_upload_image(
    file: UploadFile = File(...),
    kind: str = Query("product", pattern="^(product|logo)$"),
    product_id: Optional[str] = Query(None),
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
) -> Dict[str, str]:
    _, profile = seller_ctx
    seller_id = profile["seller_id"]
    payload = await file.read()
    settings = get_settings()
    if len(payload) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Image exceeds maximum upload size.")

    folder = (
        cloudinary_service.seller_logo_folder(seller_id)
        if kind == "logo"
        else cloudinary_service.seller_product_folder(seller_id, product_id or f"draft-{uuid.uuid4().hex[:8]}")
    )
    try:
        return cloudinary_service.upload_bytes(payload, folder=folder, max_dim=1280)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Cloudinary upload failed: {exc}") from exc


@router.get("/products", response_model=List[ProductResponse])
def seller_list_products(
    status_filter: Optional[str] = Query(None, alias="status"),
    search: Optional[str] = Query(None),
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    _, profile = seller_ctx
    return list_seller_products(db, seller_id=profile["seller_id"], status_filter=status_filter, search=search)


@router.get("/products/{product_id}", response_model=ProductResponse)
def seller_get_product(
    product_id: str,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    prod = get_product_by_id(db, product_id, include_inactive_for_seller=profile["seller_id"])
    if prod.get("seller_id") != profile["seller_id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You do not own this product.")
    return prod


@router.post("/products", response_model=ProductResponse, status_code=status.HTTP_201_CREATED)
def seller_create_product(
    payload: ProductCreateRequest,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return create_seller_product(db, seller_profile=profile, payload=payload)


@router.put("/products/{product_id}", response_model=ProductResponse)
def seller_update_product(
    product_id: str,
    payload: ProductUpdateRequest,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return update_seller_product(db, seller_id=profile["seller_id"], product_id=product_id, payload=payload)


@router.delete("/products/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def seller_delete_product(
    product_id: str,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> None:
    _, profile = seller_ctx
    delete_seller_product(db, seller_id=profile["seller_id"], product_id=product_id)


@router.get("/orders", response_model=List[SellerSubOrderResponse])
def seller_list_orders(
    order_status: Optional[str] = Query(None),
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    _, profile = seller_ctx
    return list_seller_sub_orders(db, seller_id=profile["seller_id"], status_filter=order_status)


@router.post("/orders/{sub_order_id}/confirm", response_model=SellerSubOrderResponse)
def seller_confirm_order(
    sub_order_id: str,
    payload: SellerOrderConfirmRequest = SellerOrderConfirmRequest(),
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return confirm_seller_sub_order(
        db,
        seller_profile=profile,
        sub_order_id=sub_order_id,
        payload=payload,
    )


@router.get("/orders/{sub_order_id}/label")
def seller_download_shipping_label(
    sub_order_id: str,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Response:
    _, profile = seller_ctx
    sub = db["seller_orders"].find_one({"id": sub_order_id}, {"_id": 0})
    if not sub:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Seller sub-order not found.")
    if sub.get("seller_id") != profile["seller_id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this shipping label.")
    pdf_bytes = generate_shipping_label_pdf(sub, profile)
    filename = f"shipping-label-{sub.get('sub_order_number', sub_order_id)}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.put("/orders/{sub_order_id}/status", response_model=SellerSubOrderResponse)
def seller_update_order_status(
    sub_order_id: str,
    payload: SellerOrderStatusUpdateRequest,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return update_seller_sub_order_status(
        db,
        seller_id=profile["seller_id"],
        sub_order_id=sub_order_id,
        payload=payload,
        seller_profile=profile,
    )
