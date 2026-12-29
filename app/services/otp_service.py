"""Cryptographic 6-digit OTP generation, hashed storage, cooldown, and single-use verification."""

from datetime import datetime, timedelta, timezone
import hmac
import secrets
from typing import Any, Dict, Tuple
import uuid

from fastapi import HTTPException, status
from pymongo.database import Database

from app.core.config import get_settings
from app.core.security import hash_token_or_otp, rate_limiter
from app.services.brevo_service import brevo_service
from app.templates.emails import render_otp_email

OTP_RESEND_COOLDOWN_SECONDS = 60
OTP_MAX_ATTEMPTS = 5

PURPOSE_LABELS = {
    "register_customer": "Customer Account Verification",
    "register_seller": "Seller Store Verification",
    "admin_login": "Super Admin Security Verification",
    "forgot_password": "Password Reset",
    "verify_email": "Email Verification",
}


def issue_and_send_otp(
    db: Database,
    *,
    email: str,
    purpose: str,
    recipient_name: str = "",
    user_id: str | None = None,
) -> Dict[str, Any]:
    """Create a hashed 6-digit OTP with 5-min expiry, enforce cooldown, and email via Brevo."""
    email_norm = email.strip().lower()
    if purpose not in PURPOSE_LABELS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported OTP purpose.")

    rate_limiter.check(f"otp_send:{email_norm}", max_requests=6, window_seconds=300)

    now = datetime.now(timezone.utc)
    latest = db["email_otps"].find_one(
        {"email": email_norm, "purpose": purpose, "used": False},
        sort=[("created_at", -1)],
    )
    if latest and latest.get("created_at"):
        created_at = latest["created_at"]
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        elapsed = (now - created_at).total_seconds()
        if elapsed < OTP_RESEND_COOLDOWN_SECONDS:
            wait_sec = int(OTP_RESEND_COOLDOWN_SECONDS - elapsed) + 1
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Please wait {wait_sec}s before requesting another OTP.",
            )

    # Invalidate previous unused OTPs for this email & purpose
    db["email_otps"].update_many(
        {"email": email_norm, "purpose": purpose, "used": False},
        {"$set": {"used": True}},
    )

    settings = get_settings()
    expiry_minutes = max(1, settings.OTP_EXPIRY_MINUTES)
    otp_code = f"{secrets.randbelow(900000) + 100000}"

    otp_doc = {
        "id": str(uuid.uuid4()),
        "email": email_norm,
        "purpose": purpose,
        "otp_hash": hash_token_or_otp(f"{email_norm}:{purpose}:{otp_code}"),
        "attempts": 0,
        "used": False,
        "created_at": now,
        "expires_at": now + timedelta(minutes=expiry_minutes),
    }
    db["email_otps"].insert_one(otp_doc)

    html_body = render_otp_email(
        recipient_name=recipient_name or email_norm.split("@")[0],
        otp_code=otp_code,
        purpose_label=PURPOSE_LABELS[purpose],
        expiry_minutes=expiry_minutes,
    )
    delivery = brevo_service.send_email(
        to_email=email_norm,
        to_name=recipient_name or email_norm,
        subject=f"Your Maison Véra Verification Code ({PURPOSE_LABELS[purpose]})",
        html_content=html_body,
        user_id=user_id,
        category=f"otp_{purpose}",
    )

    return {
        "email": email_norm,
        "purpose": purpose,
        "expires_in_minutes": expiry_minutes,
        "email_sent": bool(delivery.get("sent")),
        "delivery_status": delivery.get("status", "unknown"),
        "delivery_note": delivery.get("reason"),
    }


def verify_otp_code(
    db: Database,
    *,
    email: str,
    purpose: str,
    otp_code: str,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify a 6-digit OTP once, enforcing expiry and max attempt count."""
    email_norm = email.strip().lower()
    rate_limiter.check(f"otp_verify:{email_norm}", max_requests=10, window_seconds=300)

    otp_doc = db["email_otps"].find_one(
        {"email": email_norm, "purpose": purpose, "used": False},
        sort=[("created_at", -1)],
    )
    if not otp_doc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No active OTP found. Please request a new verification code.",
        )

    now = datetime.now(timezone.utc)
    expires_at = otp_doc["expires_at"]
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if now > expires_at:
        db["email_otps"].update_one({"id": otp_doc["id"]}, {"$set": {"used": True}})
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Verification code has expired. Please request a new OTP.",
        )

    attempts = int(otp_doc.get("attempts", 0))
    if attempts >= OTP_MAX_ATTEMPTS:
        db["email_otps"].update_one({"id": otp_doc["id"]}, {"$set": {"used": True}})
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Maximum OTP verification attempts exceeded. Request a new code.",
        )

    candidate_hash = hash_token_or_otp(f"{email_norm}:{purpose}:{otp_code.strip()}")
    if not hmac.compare_digest(candidate_hash, otp_doc["otp_hash"]):
        new_attempts = attempts + 1
        updates: Dict[str, Any] = {"attempts": new_attempts}
        if new_attempts >= OTP_MAX_ATTEMPTS:
            updates["used"] = True
        db["email_otps"].update_one({"id": otp_doc["id"]}, {"$set": updates})
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid verification code.",
        )

    # Single-use consumption
    db["email_otps"].update_one(
        {"id": otp_doc["id"]},
        {"$set": {"used": True, "verified_at": now}},
    )
    return True, otp_doc
