"""Multi-vendor product and variant schemas."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from app.utils.validators import normalize_gender
from .seller import ImageAssetSchema

ProductGender = Literal["men", "women", "boys", "girls", "kids", "unisex"]


class VariantInputSchema(BaseModel):
    size: str = Field(..., min_length=1, max_length=20)
    color: str = Field(..., min_length=1, max_length=40)
    stock: int = Field(default=0, ge=0)
    sku: str = Field(..., min_length=2, max_length=60)


class VariantResponseSchema(BaseModel):
    id: str
    product_id: str
    seller_id: str
    size: str
    color: str
    stock: int
    sku: str


class SizeChartRowSchema(BaseModel):
    size: str
    chest: Optional[str] = ""
    waist: Optional[str] = ""
    length: Optional[str] = ""


class ProductCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    description: str = Field(..., min_length=5, max_length=4000)
    brand: str = Field(..., min_length=1, max_length=100)
    gender: ProductGender
    category: str = Field(..., min_length=2, max_length=60)
    subcategory: str = Field("", max_length=80)
    sku: str = Field(..., min_length=2, max_length=60)
    regular_price: float = Field(..., gt=0)
    selling_price: float = Field(..., gt=0)
    material: str = Field("", max_length=120)
    shipping_info: str = Field("Dispatches within 2-4 business days", max_length=300)
    images: List[ImageAssetSchema] = Field(default_factory=list)
    tryon_image: Optional[ImageAssetSchema] = None
    garment_image: Optional[str] = None
    vton_category: Optional[Literal["tops", "bottoms", "one-pieces"]] = None
    garment_photo_type: Literal["model", "flat-lay"] = "flat-lay"
    tryon_enabled: bool = True
    status: Literal["active", "inactive", "draft"] = "active"
    size_chart: List[SizeChartRowSchema] = Field(default_factory=list)
    variants: List[VariantInputSchema] = Field(..., min_length=1)

    @field_validator("gender", mode="before")
    @classmethod
    def coerce_gender(cls, v: Any) -> Any:
        if isinstance(v, str):
            return normalize_gender(v)
        return v

    @model_validator(mode="after")
    def validate_prices(self) -> "ProductCreateRequest":
        if self.selling_price > self.regular_price:
            raise ValueError("Selling price cannot exceed regular price.")
        return self


class ProductUpdateRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=2, max_length=160)
    description: Optional[str] = Field(None, min_length=5, max_length=4000)
    brand: Optional[str] = Field(None, min_length=1, max_length=100)
    gender: Optional[ProductGender] = None

    @field_validator("gender", mode="before")
    @classmethod
    def coerce_gender(cls, v: Any) -> Any:
        if isinstance(v, str) and v.strip():
            return normalize_gender(v)
        return v
    category: Optional[str] = Field(None, min_length=2, max_length=60)
    subcategory: Optional[str] = Field(None, max_length=80)
    sku: Optional[str] = Field(None, min_length=2, max_length=60)
    regular_price: Optional[float] = Field(None, gt=0)
    selling_price: Optional[float] = Field(None, gt=0)
    material: Optional[str] = Field(None, max_length=120)
    shipping_info: Optional[str] = Field(None, max_length=300)
    images: Optional[List[ImageAssetSchema]] = None
    tryon_image: Optional[ImageAssetSchema] = None
    vton_category: Optional[Literal["tops", "bottoms", "one-pieces"]] = None
    garment_photo_type: Optional[Literal["model", "flat-lay"]] = None
    tryon_enabled: Optional[bool] = None
    status: Optional[Literal["active", "inactive", "draft"]] = None
    size_chart: Optional[List[SizeChartRowSchema]] = None
    variants: Optional[List[VariantInputSchema]] = None


class ProductResponse(BaseModel):
    id: str
    seller_id: str
    store_id: str
    store_name: str = ""
    name: str
    description: str
    brand: str = ""
    gender: str
    category: str
    subcategory: str = ""
    sku: str = ""
    regular_price: float
    selling_price: float
    price: float
    discount_price: Optional[float] = None
    discount_percent: float = 0.0
    material: str = ""
    shipping_info: str = ""
    images: List[ImageAssetSchema] = Field(default_factory=list)
    tryon_image: Optional[ImageAssetSchema] = None
    gallery_images: List[str] = Field(default_factory=list)
    garment_image: str = ""
    vton_category: Literal["tops", "bottoms", "one-pieces"]
    garment_photo_type: Literal["model", "flat-lay"]
    tryon_enabled: bool = True
    size_chart: List[Dict[str, Any]] = Field(default_factory=list)
    sizes: List[str] = Field(default_factory=list)
    colors: List[str] = Field(default_factory=list)
    variants: List[VariantResponseSchema] = Field(default_factory=list)
    total_stock: int = 0
    stock: int = 0
    status: str = "active"
    featured: bool = False
    trending: bool = False
    new_arrival: bool = True
    created_at: datetime
    updated_at: datetime


class ProductListResponse(BaseModel):
    items: List[ProductResponse]
    total: int
    page: int
    limit: int
