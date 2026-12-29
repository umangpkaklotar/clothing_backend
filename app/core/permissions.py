"""Role-based access control and seller status permission dependencies."""

from typing import Any, Callable, Dict, Tuple

from fastapi import Depends, HTTPException, status
from pymongo.database import Database

from .security import get_current_user, get_db_dependency


def require_roles(*allowed_roles: str) -> Callable[..., Dict[str, Any]]:
    def _dependency(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if current_user.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access restricted to roles: {', '.join(allowed_roles)}",
            )
        return current_user

    return _dependency


def get_current_admin(current_user: Dict[str, Any] = Depends(require_roles("admin"))) -> Dict[str, Any]:
    return current_user


def get_current_customer(current_user: Dict[str, Any] = Depends(require_roles("customer"))) -> Dict[str, Any]:
    return current_user


def get_current_seller_with_profile(
    current_user: Dict[str, Any] = Depends(require_roles("seller")),
    db: Database = Depends(get_db_dependency),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (user_doc, seller_profile_doc) for any seller (pending, approved, or suspended)."""
    profile = db["seller_profiles"].find_one({"user_id": current_user["id"]}, {"_id": 0})
    if not profile:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Seller store profile not found.",
        )
    return current_user, profile


def get_approved_seller(
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_current_seller_with_profile),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Ensure seller is approved by Super Admin before publishing or managing products/orders."""
    user, profile = seller_ctx
    status_val = profile.get("status", "pending")
    if status_val != "approved":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Seller account is '{status_val}'. Only approved sellers can manage marketplace products.",
        )
    return user, profile
