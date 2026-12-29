"""MongoDB document builders for users and seller_profiles."""

from datetime import datetime, timezone
import re
from typing import Any, Dict, Optional
import uuid


def _slugify_store(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return f"{slug or 'store'}-{uuid.uuid4().hex[:6]}"


def new_user_document(
    *,
    email: str,
    full_name: str,
    password_hash: str,
    role: str = "customer",
    mobile_number: str = "",
    email_verified: bool = False,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "id": str(uuid.uuid4()),
        "email": email.strip().lower(),
        "full_name": full_name.strip(),
        "mobile_number": mobile_number.strip(),
        "password_hash": password_hash,
        "role": role,
        "email_verified": bool(email_verified),
        "is_active": True,
        "failed_login_attempts": 0,
        "locked_until": None,
        "tryon_consent_default": False,
        "created_at": now,
        "updated_at": now,
    }


def new_seller_profile_document(
    *,
    user_id: str,
    owner_name: str,
    store_name: str,
    email: str,
    mobile_number: str,
    business_address: str,
    city: str,
    state: str,
    pin_code: str,
    gstin: Optional[str] = None,
    logo: Optional[Dict[str, str]] = None,
    store_description: str = "",
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    seller_id = f"SEL-{uuid.uuid4().hex[:10].upper()}"
    store_id = _slugify_store(store_name)
    return {
        "seller_id": seller_id,
        "store_id": store_id,
        "user_id": user_id,
        "owner_name": owner_name.strip(),
        "store_name": store_name.strip(),
        "email": email.strip().lower(),
        "mobile_number": mobile_number.strip(),
        "business_address": business_address.strip(),
        "city": city.strip(),
        "state": state.strip(),
        "pin_code": pin_code.strip(),
        "gstin": gstin.strip().upper() if gstin else None,
        "logo": logo,  # {"image_url": "...", "public_id": "..."}
        "store_description": store_description.strip(),
        "status": "pending",  # pending | approved | rejected | suspended
        "status_reason": None,
        "approved_by": None,
        "approved_at": None,
        "created_at": now,
        "updated_at": now,
    }
