"""Input, category, and FASHN VTON mapping validation helpers."""

import re
from typing import Dict, List, Literal, Optional

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}

VTON_CATEGORIES = {"tops", "bottoms", "one-pieces"}
GARMENT_PHOTO_TYPES = {"model", "flat-lay"}
ORDER_STATUSES = ["Pending", "Confirmed", "Packed", "Shipped", "Delivered", "Cancelled", "Returned"]

ALLOWED_GENDERS = ("men", "women", "boys", "girls", "kids", "unisex")

GENDER_ALIASES: Dict[str, str] = {
    "men": "men",
    "mens": "men",
    "man": "men",
    "male": "men",
    "women": "women",
    "womens": "women",
    "woman": "women",
    "female": "women",
    "ladies": "women",
    "boys": "boys",
    "boy": "boys",
    "girls": "girls",
    "girl": "girls",
    "kids": "kids",
    "kid": "kids",
    "child": "kids",
    "children": "kids",
    "youth": "kids",
    "toddler": "kids",
    "toddlers": "kids",
    "unisex": "unisex",
}

MEN_CATEGORIES = [
    "Shirts",
    "T-shirts",
    "Polo shirts",
    "Jackets",
    "Hoodies",
    "Sweaters",
    "Sweatshirts",
    "Jeans",
    "Trousers",
    "Pants",
    "Track Pants",
    "Joggers",
    "Shorts",
]

WOMEN_CATEGORIES = [
    "Tops",
    "T-shirts",
    "Shirts",
    "Jackets",
    "Hoodies",
    "Sweaters",
    "Sweatshirts",
    "Jeans",
    "Trousers",
    "Pants",
    "Track Pants",
    "Joggers",
    "Leggings",
    "Skirts",
    "Dresses",
    "Jumpsuits",
]

BOYS_CATEGORIES = [
    "T-shirts",
    "Shirts",
    "Polo shirts",
    "Sweatshirts",
    "Hoodies",
    "Sweaters",
    "Jackets",
    "Jeans",
    "Pants",
    "Trousers",
    "Track Pants",
    "Joggers",
    "Shorts",
]

GIRLS_CATEGORIES = [
    "Tops",
    "T-shirts",
    "Shirts",
    "Sweatshirts",
    "Hoodies",
    "Sweaters",
    "Jackets",
    "Dresses",
    "Jumpsuits",
    "Skirts",
    "Jeans",
    "Pants",
    "Trousers",
    "Track Pants",
    "Joggers",
    "Leggings",
    "Shorts",
]

KIDS_AND_UNISEX_CATEGORIES = list(dict.fromkeys([*MEN_CATEGORIES, *WOMEN_CATEGORIES, *BOYS_CATEGORIES, *GIRLS_CATEGORIES]))

GENDER_ALLOWED_CATEGORIES: Dict[str, List[str]] = {
    "men": MEN_CATEGORIES,
    "women": WOMEN_CATEGORIES,
    "boys": BOYS_CATEGORIES,
    "girls": GIRLS_CATEGORIES,
    "kids": KIDS_AND_UNISEX_CATEGORIES,
    "unisex": KIDS_AND_UNISEX_CATEGORIES,
}

PRODUCT_CATEGORY_TO_VTON: Dict[str, Literal["tops", "bottoms", "one-pieces"]] = {
    "shirts": "tops",
    "t-shirts": "tops",
    "t-shirt": "tops",
    "polo shirts": "tops",
    "jackets": "tops",
    "hoodies": "tops",
    "sweaters": "tops",
    "sweatshirts": "tops",
    "tops": "tops",
    "jeans": "bottoms",
    "trousers": "bottoms",
    "pants": "bottoms",
    "track pants": "bottoms",
    "joggers": "bottoms",
    "leggings": "bottoms",
    "shorts": "bottoms",
    "skirts": "bottoms",
    "bottoms": "bottoms",
    "dresses": "one-pieces",
    "jumpsuits": "one-pieces",
    "one-pieces": "one-pieces",
}


def normalize_gender(gender: str) -> str:
    """Normalize gender labels ('Men', 'Women', 'Boys', 'Girls', 'Kids', 'Unisex')."""
    g = (gender or "").strip().lower()
    if g in GENDER_ALIASES:
        return GENDER_ALIASES[g]
    raise ValueError("Gender must be one of: 'men', 'women', 'boys', 'girls', 'kids', or 'unisex'.")


def canonicalize_gender_category(gender: str, category: str) -> str:
    """Validate and return canonical category casing for supported genders."""
    g = normalize_gender(gender)
    cat_norm = (category or "").strip().lower()
    for allowed in GENDER_ALLOWED_CATEGORIES[g]:
        if allowed.lower() == cat_norm:
            return allowed
    raise ValueError(
        f"Category '{category}' is not supported for '{g}'. "
        f"Allowed: {', '.join(GENDER_ALLOWED_CATEGORIES[g])}"
    )


def resolve_vton_category(
    product_category: Optional[str],
    explicit_vton_category: Optional[str] = None,
) -> Literal["tops", "bottoms", "one-pieces"]:
    """Determine the official FASHN VTON category from explicit override or product category."""
    if explicit_vton_category and explicit_vton_category in VTON_CATEGORIES:
        return explicit_vton_category  # type: ignore[return-value]

    if product_category:
        normalized = product_category.strip().lower()
        if normalized in PRODUCT_CATEGORY_TO_VTON:
            return PRODUCT_CATEGORY_TO_VTON[normalized]

    return "tops"


def resolve_garment_photo_type(explicit_type: Optional[str] = None) -> Literal["model", "flat-lay"]:
    if explicit_type and explicit_type in GARMENT_PHOTO_TYPES:
        return explicit_type  # type: ignore[return-value]
    return "flat-lay"


def escape_regex(text: str) -> str:
    """Escape user search text before passing to MongoDB $regex to avoid regex/NoSQL injection."""
    return re.escape(text.strip())
