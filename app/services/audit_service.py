"""Audit logging, initial Super Admin bootstrap, and Men/Women category seeding."""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, Optional
import uuid

from pymongo.database import Database

from app.core.config import get_settings
from app.core.security import hash_password
from app.models.user import new_user_document
from app.utils.validators import GENDER_ALLOWED_CATEGORIES, resolve_vton_category

logger = logging.getLogger("app.services.audit")


def log_audit_event(
    db: Database,
    *,
    actor_id: str,
    actor_email: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: str,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    try:
        db["audit_logs"].insert_one(
            {
                "id": str(uuid.uuid4()),
                "actor_id": actor_id,
                "actor_email": actor_email,
                "actor_role": actor_role,
                "action": action,
                "target_type": target_type,
                "target_id": target_id,
                "details": details or {},
                "created_at": datetime.now(timezone.utc),
            }
        )
    except Exception as exc:
        logger.warning("Failed to write audit log: %s", exc)


def ensure_initial_super_admin(db: Database) -> None:
    """
    Create the initial Super Admin from environment variables if it does not already exist.
    Never overwrites or resets an existing admin's password on restart.
    """
    settings = get_settings()
    admin_email = (settings.ADMIN_EMAIL or "").strip().lower()
    initial_password = settings.ADMIN_INITIAL_PASSWORD
    if not admin_email or not initial_password:
        logger.info("ADMIN_EMAIL or ADMIN_INITIAL_PASSWORD not set; skipping initial admin bootstrap.")
        return

    existing = db["users"].find_one({"email": admin_email})
    if existing:
        if existing.get("role") != "admin":
            logger.warning(
                "Account '%s' exists with role '%s'; not overwriting existing user.",
                admin_email,
                existing.get("role"),
            )
        return

    admin_doc = new_user_document(
        email=admin_email,
        full_name="Marketplace Super Admin",
        password_hash=hash_password(initial_password),
        role="admin",
        email_verified=True,
    )
    db["users"].insert_one(admin_doc)
    logger.info("Bootstrapped initial Super Admin account for %s", admin_email)


def ensure_default_categories(db: Database) -> None:
    """Seed Men, Women, Boys, Girls, Kids, and Unisex category metadata (never seeds products)."""
    now = datetime.now(timezone.utc)
    for gender, cats in GENDER_ALLOWED_CATEGORIES.items():
        for cat in cats:
            slug = f"{gender}-{cat.lower().replace(' ', '-')}"
            if not db["categories"].find_one({"slug": slug}):
                db["categories"].insert_one(
                    {
                        "id": str(uuid.uuid4()),
                        "slug": slug,
                        "name": cat,
                        "gender": gender,
                        "vton_category": resolve_vton_category(cat),
                        "active": True,
                        "created_at": now,
                        "updated_at": now,
                    }
                )
