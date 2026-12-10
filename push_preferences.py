"""Per-device notification preferences: what a browser has agreed to be pushed, and the one-step way out.

A push subscription is one browser on one device. Each has three switches (migrations/065_push_preferences.sql):
finished jobs, daily-bonus reminders and news. Finished jobs and news are on unless the person switches them off
(owner's choice, 2026-11-13: migration 070 turned news on for the devices that subscribed before the switches
existed, and the site asks for both when someone turns notifications on); reminders stay off until asked for.
The site has no "turn all off": when a device's last switch goes off it unsubscribes, which deletes its row.

The subscription's endpoint URL is the credential for changing its own switches, exactly as it already is for
`/unsubscribe`: it is a long unguessable address only that browser and the push service know.

What a tap on a notification does is decided here too. The site's service worker is Angular's, and it acts on a
tap only when the notification says what to do, in `data.onActionClick`: the notification body under "default",
each button under its action name. `tap_actions` builds that. The "Turn off" button of a reminder or news
notification requests GET /push/mute with the device's own mute token, which works with nobody signed in and
without opening the site.
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)

CATEGORIES = ("jobs", "reminders", "news")
_COLUMN = {"jobs": "notify_jobs", "reminders": "notify_reminders", "news": "notify_news"}
MAX_TIMEZONE_LENGTH = 64
MUTABLE_FROM_NOTIFICATION = ("reminders", "news")     # "finished job" notifications have no Turn off button


# --- what a tap does ------------------------------------------------------------------------------------

def mute_link(api_url: str, mute_token: str, category: str) -> str:
    return f"{api_url.rstrip('/')}/push/mute?t={mute_token}&c={category}"


def tap_actions(open_url: str, mute_url: Optional[str] = None) -> dict:
    """`data.onActionClick` for a notification: a tap brings the site forward (the open tab, or a new one at
    `open_url`); the button whose action is "mute" requests `mute_url` in the background."""
    actions = {"default": {"operation": "focusLastFocusedOrOpen", "url": open_url}}
    if mute_url:
        actions["mute"] = {"operation": "sendRequest", "url": mute_url}
    return actions


def with_tap_action(payload: dict) -> dict:
    """Make sure a tap on this notification opens the site. Notifications that already say what a tap does are
    returned as they are; the rest (finished image, video, LoRA) get it from their `data.url`."""
    notification = payload.get("notification") if isinstance(payload, dict) else None
    data = notification.get("data") if isinstance(notification, dict) else None
    if not isinstance(data, dict) or "onActionClick" in data or not data.get("url"):
        return payload
    payload = copy.deepcopy(payload)
    payload["notification"]["data"]["onActionClick"] = tap_actions(data["url"])
    return payload


# --- the switches ---------------------------------------------------------------------------------------


def clean_preferences(raw: Any) -> dict:
    """Keep only real true/false values for the known switches; anything else is ignored, not refused."""
    if not isinstance(raw, dict):
        return {}
    return {name: raw[name] for name in CATEGORIES if isinstance(raw.get(name), bool)}


def clean_timezone(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > MAX_TIMEZONE_LENGTH or not all(ch.isalnum() or ch in "/_+-" for ch in value):
        return None
    return value


def _as_preferences(row) -> dict:
    return {"jobs": bool(row[0]), "reminders": bool(row[1]), "news": bool(row[2])}


async def apply_preferences(acur, endpoint: str, preferences: dict, timezone: Optional[str]) -> Optional[dict]:
    """Change the given switches (and the time zone, if the database knows it) on one subscription.

    Returns the subscription's switches afterwards, or None if there is no such subscription.
    Turning reminders on also lifts an automatic pause for that account: asking again means "yes, remind me".
    """
    assignments, values = [], []
    for name, enabled in preferences.items():
        assignments.append(f"{_COLUMN[name]} = %s")
        values.append(enabled)
    if timezone:
        # Unknown names are skipped rather than stored, so the reminder query never meets a bad zone.
        assignments.append("timezone = COALESCE((SELECT name FROM pg_timezone_names WHERE name = %s), timezone)")
        values.append(timezone)
    if assignments:
        await acur.execute(
            f"UPDATE push_subscriptions SET {', '.join(assignments)} WHERE endpoint = %s "
            "RETURNING notify_jobs, notify_reminders, notify_news, user_id",
            (*values, endpoint),
        )
    else:
        await acur.execute(
            "SELECT notify_jobs, notify_reminders, notify_news, user_id FROM push_subscriptions WHERE endpoint = %s",
            (endpoint,),
        )
    row = await acur.fetchone()
    if row is None:
        return None
    if preferences.get("reminders") is True and row[3] is not None:
        await acur.execute(
            "UPDATE push_reminder_state SET paused_at = NULL, unanswered = 0 WHERE user_id = %s AND paused_at IS NOT NULL",
            (row[3],),
        )
    return _as_preferences(row)


def register_push_preference_routes(app, *, db_connection) -> None:
    router = APIRouter()

    @router.post("/push/preferences")
    async def set_push_preferences(payload: dict):
        """Read or change one device's switches. Body: {endpoint, jobs?, reminders?, news?, timezone?}."""
        endpoint = (payload or {}).get("endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            raise HTTPException(status_code=400, detail="endpoint is required")
        async with db_connection("push.preferences") as aconn:
            async with aconn.cursor() as acur:
                preferences = await apply_preferences(
                    acur, endpoint, clean_preferences(payload), clean_timezone(payload.get("timezone")))
                await aconn.commit()
        if preferences is None:
            raise HTTPException(status_code=404, detail="This device is not subscribed to notifications.")
        return {"status": "ok", "preferences": preferences}

    @router.get("/push/mute")
    async def mute_from_notification(t: str = "", c: str = ""):
        """What the "Turn off" button on a reminder or news notification requests: that kind stops for that device.

        `t` is the device's mute token, which only ever travels inside notifications sent to that device. The
        answer is the same whether or not it matched anything.
        """
        if c in MUTABLE_FROM_NOTIFICATION and 16 <= len(t) <= 64 and t.isalnum():
            async with db_connection("push.mute") as aconn:
                async with aconn.cursor() as acur:
                    await acur.execute(f"UPDATE push_subscriptions SET {_COLUMN[c]} = FALSE WHERE mute_token = %s", (t,))
                    await aconn.commit()
        return {"status": "ok"}

    @router.post("/push/detach")
    async def detach_push_subscription(payload: dict):
        """Called when someone signs out: this device stops receiving that account's notifications.

        The subscription itself stays (the browser still wants "image ready" for its own no-account jobs and
        any news it asked for); account reminders are switched off because they need an account.
        """
        endpoint = (payload or {}).get("endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            raise HTTPException(status_code=400, detail="endpoint is required")
        async with db_connection("push.detach") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(
                    "UPDATE push_subscriptions SET user_id = NULL, notify_reminders = FALSE WHERE endpoint = %s",
                    (endpoint,),
                )
                await aconn.commit()
        return {"status": "ok"}

    app.include_router(router)
