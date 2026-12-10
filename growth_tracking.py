"""Where signups come from, and which browser a job came from.

Nothing here may stop a signup or a job: every value is cleaned rather than rejected, and callers treat a
failed write as a lost measurement, not an error. No IP addresses, prompts, images or free-form text are stored.

Tables: migrations/063_signup_attribution.sql. Queue column: generation_queue.requester (existing, unused before).
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

_CLIENT_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_HOST = re.compile(r"^[a-z0-9.-]{1,255}$")
_TEXT_LIMITS = {
    "utm_source": 120, "utm_medium": 120, "utm_campaign": 200, "utm_content": 200, "utm_term": 200,
    "landing_path": 255, "signup_path": 255, "signup_cta": 40,
}
PROVIDERS = ("google", "discord")


def clean_client_id(value: Any) -> Optional[str]:
    """The id a browser made up for itself (the site's `notifications-user-id`), or None if it is not one."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if _CLIENT_ID.match(value) else None


def _clean_text(value: Any, limit: int) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = "".join(character for character in value if character.isprintable()).strip()
    return value[:limit] or None


def _clean_path(value: Any, limit: int) -> Optional[str]:
    """A site path without its query string, so nothing a visitor typed or was sent rides along."""
    text = _clean_text(value, 2000)
    if not text or not text.startswith("/"):
        return None
    return text.split("?", 1)[0].split("#", 1)[0][:limit]


def _clean_host(value: Any) -> Optional[str]:
    text = _clean_text(value, 255)
    if not text:
        return None
    text = text.lower()
    return text if _HOST.match(text) else None


def _clean_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    # A clock set far in the future is not evidence of anything.
    return parsed if parsed <= datetime.now(timezone.utc) else None


def clean_signup_attribution(raw: Any) -> Optional[dict]:
    """Turn whatever the browser sent into the columns of user_signup_attribution, or None if it sent nothing usable."""
    if not isinstance(raw, dict):
        return None
    cleaned = {name: _clean_text(raw.get(name), limit) for name, limit in _TEXT_LIMITS.items()
               if name not in ("landing_path", "signup_path")}
    cleaned["landing_path"] = _clean_path(raw.get("landing_path"), _TEXT_LIMITS["landing_path"])
    cleaned["signup_path"] = _clean_path(raw.get("signup_path"), _TEXT_LIMITS["signup_path"])
    cleaned["referrer_host"] = _clean_host(raw.get("referrer_host"))
    cleaned["first_seen_at"] = _clean_time(raw.get("first_seen_at"))
    cleaned["client_id"] = clean_client_id(raw.get("client_id"))
    cleaned["has_gclid"] = raw.get("has_gclid") is True
    if not cleaned["has_gclid"] and not any(value for name, value in cleaned.items() if name != "has_gclid"):
        return None
    return cleaned


async def record_signup_attribution(acur, user_id: str, provider: str, attribution: Optional[dict]) -> bool:
    """Store one row for a newly created account. `attribution` is the output of clean_signup_attribution."""
    if provider not in PROVIDERS:
        return False
    details = attribution or {}
    jobs_before_signup = None
    if details.get("client_id"):
        # How much this browser used the site without an account (the queue keeps about two days).
        await acur.execute(
            "SELECT COUNT(*) FROM generation_queue WHERE requester = %s AND user_id IS NULL",
            (details["client_id"],),
        )
        row = await acur.fetchone()
        jobs_before_signup = row[0] if row else None
    await acur.execute(
        """
        INSERT INTO user_signup_attribution (
            user_id, provider, utm_source, utm_medium, utm_campaign, utm_content, utm_term, has_gclid,
            referrer_host, landing_path, first_seen_at, signup_cta, signup_path, client_id, anon_jobs_before_signup
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (user_id) DO NOTHING
        """,
        (
            user_id, provider,
            details.get("utm_source"), details.get("utm_medium"), details.get("utm_campaign"),
            details.get("utm_content"), details.get("utm_term"), bool(details.get("has_gclid")),
            details.get("referrer_host"), details.get("landing_path"), details.get("first_seen_at"),
            details.get("signup_cta"), details.get("signup_path"), details.get("client_id"), jobs_before_signup,
        ),
    )
    return True


async def record_signup_attribution_safely(aconn, acur, user_id: str, provider: str, raw_attribution: Any) -> None:
    """Call after the new account is committed. A failure here (for example the table not existing yet)
    is logged and rolled back; the signup itself is already safe."""
    try:
        await record_signup_attribution(acur, user_id, provider, clean_signup_attribution(raw_attribution))
        await aconn.commit()
    except Exception as error:
        logger.warning("signup_attribution_not_recorded provider=%s error=%s", provider, error)
        try:
            await aconn.rollback()
        except Exception:
            pass
