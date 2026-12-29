"""Cart, wishlist, saved addresses, and multi-vendor order schemas."""

from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class CartAddRequest(BaseModel):
    product_id: str
    variant_id: Optional[str] = None
    size: str
    color: str = "Default"
    quantity: int = Field(default=1, ge=1, le=20)


class CartUpdateRequest(BaseModel):
    quantity: int = Field(..., ge=1, le=20)
    size: Optional[str] = None
    color: Optional[str] = None


class CartItemResponse(BaseModel):
    item_id: str
    product_id: str
    variant_id: str
    seller_id: str
    store_id: str
    store_name: str
    name: str
    sku: str
    price: float
    discount_price: Optional[float] = None
    unit_price: float
    size: str
    color: str
    quantity: int
    image: str
    vton_category: str
    stock: int


class CartResponse(BaseModel):
    items: List[CartItemResponse]
    subtotal: float
    total_items: int


class WishlistAddRequest(BaseModel):
    product_id: str


class ShippingAddressSchema(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=3, max_length=160)
    phone: str = Field(..., min_length=5, max_length=30)
    address_line1: str = Field(..., min_length=4, max_length=200)
    address_line2: Optional[str] = Field("", max_length=200)
    city: str = Field(..., min_length=2, max_length=100)
    state: str = Field(..., min_length=2, max_length=100)
    postal_code: str = Field(..., min_length=3, max_length=24)
    country: str = Field("India", min_length=2, max_length=100)


class AddressCreateRequest(ShippingAddressSchema):
    label: str = Field("Home", max_length=40)
    is_default: bool = False


class AddressResponse(ShippingAddressSchema):
    id: str
    user_id: str
    label: str
    is_default: bool
    created_at: datetime


class OrderCreateRequest(BaseModel):
    shipping_address: ShippingAddressSchema
    payment_mode: Literal["cod_demo", "demo_checkout"] = "cod_demo"
    notes: Optional[str] = Field("", max_length=500)


class OrderItemResponse(BaseModel):
    product_id: str
    variant_id: str = ""
    seller_id: str = ""
    store_id: str = ""
    store_name: str = ""
    sku: str = ""
    name: str
    size: str
    color: str
    quantity: int
    unit_price: float
    line_total: float
    image: str


class TrackingEventSchema(BaseModel):
    status: str
    location: str = ""
    message: str = ""
    timestamp: datetime


class SellerSubOrderResponse(BaseModel):
    id: str
    sub_order_number: str
    order_id: str
    order_number: str
    seller_id: str
    store_id: str
    store_name: str
    customer_id: str
    items: List[OrderItemResponse]
    shipping_address: ShippingAddressSchema
    subtotal: float
    payment_mode: str
    order_status: str
    tracking_number: str = ""
    shipping_carrier: str = ""
    confirmed_at: Optional[datetime] = None
    estimated_delivery_date: Optional[datetime] = None
    tracking_events: List[TrackingEventSchema] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class OrderResponse(BaseModel):
    id: str
    order_number: str
    user_id: str
    items: List[OrderItemResponse]
    sub_orders: List[SellerSubOrderResponse] = Field(default_factory=list)
    shipping_address: ShippingAddressSchema
    subtotal: float
    shipping_fee: float
    total_amount: float
    payment_mode: str
    payment_status: str
    order_status: str
    estimated_delivery_date: Optional[datetime] = None
    notes: str = ""
    created_at: datetime


class SellerOrderConfirmRequest(BaseModel):
    shipping_carrier: Optional[str] = Field(None, max_length=80)
    tracking_number: Optional[str] = Field(None, max_length=100)


class SellerOrderStatusUpdateRequest(BaseModel):
    order_status: Literal["Pending", "Confirmed", "Packed", "Shipped", "Delivered", "Cancelled", "Returned"]
    tracking_number: Optional[str] = Field(None, max_length=100)
    shipping_carrier: Optional[str] = Field(None, max_length=80)
    location: Optional[str] = Field(None, max_length=160)
