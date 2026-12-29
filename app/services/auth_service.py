"""Multi-role authentication, OTP verification, refresh rotation, and password management."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import HTTPException, status
from pymongo.database import Database

from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    hash_token_or_otp,
    rate_limiter,
    verify_password,
)
from app.models.user import new_seller_profile_document, new_user_document
from app.schemas.user import (
    ChangePasswordRequest,
    CustomerRegisterRequest,
    ResetPasswordRequest,
    SellerRegisterRequest,
    UserLoginRequest,
    UserProfileUpdateRequest,
)
from app.services.brevo_service import brevo_service
from app.services.otp_service import issue_and_send_otp, verify_otp_code
from app.templates.emails import render_security_email

MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 10


def sanitize_user(user_doc: Dict[str, Any], db: Optional[Database] = None) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "id": user_doc["id"],
        "email": user_doc["email"],
        "full_name": user_doc["full_name"],
        "mobile_number": user_doc.get("mobile_number", ""),
        "role": user_doc.get("role", "customer"),
        "email_verified": user_doc.get("email_verified", False),
        "is_active": user_doc.get("is_active", True),
        "tryon_consent_default": user_doc.get("tryon_consent_default", False),
        "seller_id": None,
        "store_id": None,
        "store_name": None,
        "seller_status": None,
        "created_at": user_doc["created_at"],
    }
    if data["role"] == "seller" and db is not None:
        seller = db["seller_profiles"].find_one({"user_id": user_doc["id"]}, {"_id": 0})
        if seller:
            data["seller_id"] = seller.get("seller_id")
            data["store_id"] = seller.get("store_id")
            data["store_name"] = seller.get("store_name")
            data["seller_status"] = seller.get("status")
    return data


def _issue_session_tokens(db: Database, user_doc: Dict[str, Any]) -> Dict[str, Any]:
    role = user_doc.get("role", "customer")
    access_token = create_access_token(subject=user_doc["id"], extra_claims={"role": role})
    refresh_token, jti, expires_at = create_refresh_token(subject=user_doc["id"], role=role)

    db["refresh_tokens"].insert_one(
        {
            "jti": jti,
            "user_id": user_doc["id"],
            "token_hash": hash_token_or_otp(refresh_token),
            "revoked": False,
            "created_at": datetime.now(timezone.utc),
            "expires_at": expires_at,
        }
    )

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user": sanitize_user(user_doc, db=db),
    }


def register_customer(db: Database, payload: CustomerRegisterRequest) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    if db["users"].find_one({"email": email_norm}):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    user_doc = new_user_document(
        email=email_norm,
        full_name=payload.full_name,
        mobile_number=payload.mobile_number,
        password_hash=hash_password(payload.password),
        role="customer",
        email_verified=False,
    )
    db["users"].insert_one(user_doc)

    otp_meta = issue_and_send_otp(
        db,
        email=email_norm,
        purpose="register_customer",
        recipient_name=payload.full_name,
        user_id=user_doc["id"],
    )

    session = _issue_session_tokens(db, user_doc)
    return {**session, "otp": otp_meta}


def register_seller(db: Database, payload: SellerRegisterRequest) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    if db["users"].find_one({"email": email_norm}):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

    # Never allow duplicate store names with conflicting identities if desired; store_id has unique suffix
    user_doc = new_user_document(
        email=email_norm,
        full_name=payload.full_name,
        mobile_number=payload.mobile_number,
        password_hash=hash_password(payload.password),
        role="seller",
        email_verified=False,
    )
    db["users"].insert_one(user_doc)

    logo_asset = None
    if payload.store_logo_url:
        logo_asset = {
            "image_url": payload.store_logo_url,
            "public_id": payload.store_logo_public_id,
        }

    seller_profile = new_seller_profile_document(
        user_id=user_doc["id"],
        owner_name=payload.full_name,
        store_name=payload.store_name,
        email=email_norm,
        mobile_number=payload.mobile_number,
        business_address=payload.business_address,
        city=payload.city,
        state=payload.state,
        pin_code=payload.pin_code,
        gstin=payload.gstin,
        logo=logo_asset,
        store_description=payload.store_description,
    )
    try:
        db["seller_profiles"].insert_one(seller_profile)
    except Exception:
        db["users"].delete_one({"id": user_doc["id"]})
        raise

    otp_meta = issue_and_send_otp(
        db,
        email=email_norm,
        purpose="register_seller",
        recipient_name=payload.full_name,
        user_id=user_doc["id"],
    )

    session = _issue_session_tokens(db, user_doc)
    return {**session, "otp": otp_meta}


def verify_user_otp(db: Database, email: str, purpose: str, otp_code: str) -> Dict[str, Any]:
    verify_otp_code(db, email=email, purpose=purpose, otp_code=otp_code)
    email_norm = email.strip().lower()
    user_doc = db["users"].find_one({"email": email_norm})
    if user_doc and purpose in {"register_customer", "register_seller", "verify_email"}:
        db["users"].update_one(
            {"id": user_doc["id"]},
            {"$set": {"email_verified": True, "updated_at": datetime.now(timezone.utc)}},
        )
        user_doc = db["users"].find_one({"id": user_doc["id"]})
    return {
        "verified": True,
        "email": email_norm,
        "purpose": purpose,
        "user": sanitize_user(user_doc, db=db) if user_doc else None,
    }


def login_user(db: Database, payload: UserLoginRequest, client_ip: str = "unknown") -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    rate_limiter.check(f"login:{client_ip}:{email_norm}", max_requests=10, window_seconds=300)

    user_doc = db["users"].find_one({"email": email_norm})
    now = datetime.now(timezone.utc)

    if user_doc and user_doc.get("locked_until"):
        locked_until = user_doc["locked_until"]
        if locked_until.tzinfo is None:
            locked_until = locked_until.replace(tzinfo=timezone.utc)
        if now < locked_until:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Account temporarily locked due to repeated failed login attempts. Try again later.",
            )

    if not user_doc or not verify_password(payload.password, user_doc.get("password_hash", "")):
        if user_doc:
            attempts = int(user_doc.get("failed_login_attempts", 0)) + 1
            updates: Dict[str, Any] = {"failed_login_attempts": attempts, "updated_at": now}
            if attempts >= MAX_FAILED_LOGINS:
                updates["locked_until"] = now + timedelta(minutes=LOCKOUT_MINUTES)
            db["users"].update_one({"id": user_doc["id"]}, {"$set": updates})
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    if not user_doc.get("is_active", True):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled.")

    actual_role = user_doc.get("role", "customer")
    if payload.expected_role and actual_role != payload.expected_role:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"This login portal is for '{payload.expected_role}' accounts only.",
        )

    # Optional admin email OTP verification when otp_code is provided
    if actual_role == "admin" and payload.otp_code:
        verify_otp_code(db, email=email_norm, purpose="admin_login", otp_code=payload.otp_code)

    db["users"].update_one(
        {"id": user_doc["id"]},
        {"$set": {"failed_login_attempts": 0, "locked_until": None, "updated_at": now}},
    )
    user_doc = db["users"].find_one({"id": user_doc["id"]})
    return _issue_session_tokens(db, user_doc)  # type: ignore[arg-type]


def refresh_user_session(db: Database, refresh_token_str: str) -> Dict[str, Any]:
    payload = decode_token(refresh_token_str, expected_type="refresh")
    jti = payload.get("jti")
    user_id = payload.get("sub")
    if not jti or not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token.")

    stored = db["refresh_tokens"].find_one({"jti": jti, "user_id": user_id})
    if not stored or stored.get("revoked"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token has been revoked.")

    # Rotate refresh token: revoke old one immediately
    db["refresh_tokens"].update_one({"jti": jti}, {"$set": {"revoked": True}})

    user_doc = db["users"].find_one({"id": user_id})
    if not user_doc or not user_doc.get("is_active", True):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account unavailable.")

    return _issue_session_tokens(db, user_doc)


def logout_user(db: Database, user_id: str, refresh_token_str: Optional[str] = None) -> None:
    if refresh_token_str:
        try:
            payload = decode_token(refresh_token_str, expected_type="refresh")
            if payload.get("jti"):
                db["refresh_tokens"].update_one(
                    {"jti": payload["jti"], "user_id": user_id},
                    {"$set": {"revoked": True}},
                )
                return
        except HTTPException:
            pass
    db["refresh_tokens"].update_many({"user_id": user_id, "revoked": False}, {"$set": {"revoked": True}})


def request_password_reset(db: Database, email: str) -> Dict[str, Any]:
    email_norm = email.strip().lower()
    user_doc = db["users"].find_one({"email": email_norm})
    if not user_doc:
        # Return uniform response to prevent email enumeration
        return {
            "email": email_norm,
            "purpose": "forgot_password",
            "expires_in_minutes": get_settings().OTP_EXPIRY_MINUTES,
            "email_sent": True,
            "delivery_status": "queued",
        }
    return issue_and_send_otp(
        db,
        email=email_norm,
        purpose="forgot_password",
        recipient_name=user_doc.get("full_name", ""),
        user_id=user_doc["id"],
    )


def reset_password_with_otp(db: Database, payload: ResetPasswordRequest) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    verify_otp_code(db, email=email_norm, purpose="forgot_password", otp_code=payload.otp_code)

    user_doc = db["users"].find_one({"email": email_norm})
    if not user_doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found.")

    now = datetime.now(timezone.utc)
    db["users"].update_one(
        {"id": user_doc["id"]},
        {
            "$set": {
                "password_hash": hash_password(payload.new_password),
                "failed_login_attempts": 0,
                "locked_until": None,
                "updated_at": now,
            }
        },
    )
    # Revoke active refresh tokens on password reset
    db["refresh_tokens"].update_many({"user_id": user_doc["id"]}, {"$set": {"revoked": True}})

    brevo_service.send_email(
        to_email=email_norm,
        to_name=user_doc.get("full_name", ""),
        subject="Your Maison Véra Password Was Reset",
        html_content=render_security_email(
            user_doc.get("full_name", ""),
            "Your account password was reset via email OTP verification.",
        ),
        user_id=user_doc["id"],
        category="security_password_reset",
    )
    return {"message": "Password reset successfully."}


def change_user_password(db: Database, user_doc: Dict[str, Any], payload: ChangePasswordRequest) -> Dict[str, Any]:
    if not verify_password(payload.current_password, user_doc.get("password_hash", "")):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")

    now = datetime.now(timezone.utc)
    db["users"].update_one(
        {"id": user_doc["id"]},
        {"$set": {"password_hash": hash_password(payload.new_password), "updated_at": now}},
    )
    db["refresh_tokens"].update_many({"user_id": user_doc["id"]}, {"$set": {"revoked": True}})

    brevo_service.send_email(
        to_email=user_doc["email"],
        to_name=user_doc.get("full_name", ""),
        subject="Security Alert: Password Changed",
        html_content=render_security_email(
            user_doc.get("full_name", ""),
            "Your account password was updated from account settings.",
        ),
        user_id=user_doc["id"],
        category="security_password_change",
    )
    return {"message": "Password updated successfully."}


def update_user_profile(db: Database, user_id: str, payload: UserProfileUpdateRequest) -> Dict[str, Any]:
    updates: Dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}
    if payload.full_name is not None:
        updates["full_name"] = payload.full_name.strip()
    if payload.mobile_number is not None:
        updates["mobile_number"] = payload.mobile_number.strip()
    if payload.tryon_consent_default is not None:
        updates["tryon_consent_default"] = payload.tryon_consent_default

    db["users"].update_one({"id": user_id}, {"$set": updates})
    updated = db["users"].find_one({"id": user_id}, {"_id": 0})
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return sanitize_user(updated, db=db)
