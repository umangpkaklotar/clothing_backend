"""Seller store profile, analytics, and admin moderation schemas."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ImageAssetSchema(BaseModel):
    image_url: str
    public_id: Optional[str] = None


class SellerProfileResponse(BaseModel):
    seller_id: str
    store_id: str
    user_id: str
    owner_name: str
    store_name: str
    email: str
    mobile_number: str
    business_address: str
    city: str
    state: str
    pin_code: str
    gstin: Optional[str] = None
    logo: Optional[ImageAssetSchema] = None
    store_description: str = ""
    status: str
    status_reason: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class SellerProfileUpdateRequest(BaseModel):
    owner_name: Optional[str] = Field(None, min_length=2, max_length=100)
    store_name: Optional[str] = Field(None, min_length=2, max_length=120)
    mobile_number: Optional[str] = Field(None, min_length=7, max_length=20)
    business_address: Optional[str] = Field(None, min_length=5, max_length=300)
    city: Optional[str] = Field(None, min_length=2, max_length=80)
    state: Optional[str] = Field(None, min_length=2, max_length=80)
    pin_code: Optional[str] = Field(None, min_length=4, max_length=16)
    gstin: Optional[str] = Field(None, max_length=20)
    store_description: Optional[str] = Field(None, max_length=1000)
    logo: Optional[ImageAssetSchema] = None


class SellerModerationRequest(BaseModel):
    reason: Optional[str] = Field("", max_length=400)


class SellerDashboardResponse(BaseModel):
    seller_profile: SellerProfileResponse
    total_products: int
    active_products: int
    out_of_stock_products: int
    low_stock_variants: int
    pending_orders: int
    completed_orders: int
    cancelled_orders: int
    total_sales: int
    total_revenue: float
    revenue_series: List[Dict[str, Any]]
    recent_bulk_imports: List[Dict[str, Any]]
