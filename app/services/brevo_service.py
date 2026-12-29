"""Brevo HTTPS API v3 transactional email client (non-blocking and secret-safe)."""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, Optional
import uuid

import httpx

from app.core.config import get_settings
from app.core.database import db_manager

logger = logging.getLogger("app.services.brevo")

BREVO_SMTP_EMAIL_URL = "https://api.brevo.com/v3/smtp/email"


class BrevoService:
    """Sends transactional HTML emails via Brevo REST API v3 without SMTP dependencies."""

    def send_email(
        self,
        *,
        to_email: str,
        to_name: str,
        subject: str,
        html_content: str,
        user_id: Optional[str] = None,
        category: str = "transactional",
    ) -> Dict[str, Any]:
        settings = get_settings()
        if not settings.brevo_enabled:
            result = {
                "sent": False,
                "status": "skipped",
                "reason": "Brevo API credentials or verified sender email are not configured.",
            }
            self._record_notification(user_id, to_email, category, subject, result)
            return result

        payload = {
            "sender": {
                "name": settings.BREVO_SENDER_NAME,
                "email": settings.BREVO_SENDER_EMAIL,
            },
            "to": [{"email": to_email, "name": to_name or to_email}],
            "subject": subject,
            "htmlContent": html_content,
        }
        headers = {
            "accept": "application/json",
            "content-type": "application/json",
            "api-key": settings.BREVO_API_KEY,
        }

        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(BREVO_SMTP_EMAIL_URL, json=payload, headers=headers)
            if 200 <= resp.status_code < 300:
                message_id = None
                try:
                    message_id = resp.json().get("messageId")
                except Exception:
                    pass
                result = {"sent": True, "status": "sent", "message_id": message_id}
                self._record_notification(user_id, to_email, category, subject, result)
                return result

            # Never log API keys or full secret headers
            err_msg = f"Brevo API HTTP {resp.status_code}"
            logger.warning("Brevo delivery failed (%s) for category=%s", err_msg, category)
            result = {"sent": False, "status": "failed", "reason": err_msg}
            self._record_notification(user_id, to_email, category, subject, result)
            return result
        except Exception as exc:
            err_msg = f"Brevo connection error: {exc.__class__.__name__}"
            logger.warning("Brevo delivery error for category=%s: %s", category, err_msg)
            result = {"sent": False, "status": "failed", "reason": err_msg}
            self._record_notification(user_id, to_email, category, subject, result)
            return result

    @staticmethod
    def _record_notification(
        user_id: Optional[str],
        recipient_email: str,
        category: str,
        subject: str,
        delivery: Dict[str, Any],
    ) -> None:
        if not db_manager.connected or db_manager.db is None:
            return
        try:
            db_manager.db["notifications"].insert_one(
                {
                    "id": str(uuid.uuid4()),
                    "user_id": user_id,
                    "recipient_email": recipient_email,
                    "category": category,
                    "subject": subject,
                    "sent": bool(delivery.get("sent")),
                    "status": delivery.get("status", "unknown"),
                    "reason": delivery.get("reason"),
                    "message_id": delivery.get("message_id"),
                    "created_at": datetime.now(timezone.utc),
                }
            )
        except Exception:
            pass


brevo_service = BrevoService()
