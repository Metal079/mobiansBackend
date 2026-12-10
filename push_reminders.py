"""Daily-bonus reminders by web push, built so they cannot become a nuisance.

Who is reminded: only someone who turned reminders on for a device (migrations/065_push_preferences.sql),
claimed the bonus yesterday (so there is a streak to keep) and has not claimed today.

How often and when:
  * at most once per site day, sent in the early evening of the device's own time zone (18:00-20:59),
    but never in the first two hours of a site day (the bonus day runs midnight to midnight in
    America/Chicago, which for some zones starts in the evening);
  * a reminder nobody acts on breaks the streak, and with no streak there is nothing to remind about,
    so it stops by itself until the person claims again on their own;
  * after three reminders in a row that were not followed by a claim the same day, reminders are paused
    for that account until they switch them on again;
  * a newer reminder replaces an older one instead of stacking (`tag`), and it expires at the reset so it
    can never arrive too late to act on;
  * every reminder carries a "Turn off reminders" button, which switches them off for that device without
    opening the site (push_preferences.py: tap_actions, GET /push/mute).

Off unless PUSH_REMINDERS_ENABLED=1. With PUSH_REMINDERS_DRY_RUN=1 it only logs how many it would send.
Safe in every backend process: an advisory lock keeps one process scanning, and each account's daily
reminder is claimed with a single conditional upsert.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Awaitable, Callable

from push_preferences import mute_link, tap_actions

logger = logging.getLogger(__name__)

SITE_TIME_ZONE = "America/Chicago"      # the clock CURRENT_DATE and the daily bonus use
CHECK_INTERVAL_SECONDS = 10 * 60
FIRST_CHECK_DELAY_SECONDS = 120
LOCAL_SEND_HOURS = (18, 20)             # 18:00 to 20:59 on the device's clock
MIN_HOURS_INTO_SITE_DAY = 2
MAX_UNANSWERED = 3
STATEMENT_TIMEOUT = "20s"
BATCH_LIMIT = 200
_LOCK_KEY = 6402002

SendWebPush = Callable[..., Awaitable[bool]]

CANDIDATES_SQL = f"""
    WITH site AS (
        SELECT (NOW() AT TIME ZONE '{SITE_TIME_ZONE}')::date AS today,
               ((NOW() AT TIME ZONE '{SITE_TIME_ZONE}')::date)::timestamp AT TIME ZONE '{SITE_TIME_ZONE}' AS day_start
    )
    SELECT u.id, COALESCE(u.daily_bonus_streak, 0), site.today, st.last_sent_on, COALESCE(st.unanswered, 0),
           -- Did they claim on the day of the previous reminder?
           st.last_sent_on IS NOT NULL AND EXISTS (
               SELECT 1 FROM credit_transactions claim
               WHERE claim.user_id = u.id AND claim.transaction_type = 'daily_bonus'
                 AND claim.created_at >= (st.last_sent_on)::timestamp AT TIME ZONE '{SITE_TIME_ZONE}'
                 AND claim.created_at < (st.last_sent_on + 1)::timestamp AT TIME ZONE '{SITE_TIME_ZONE}'
           ),
           GREATEST(60, EXTRACT(EPOCH FROM (site.day_start + INTERVAL '1 day' - NOW()))::int)
    FROM users u
    CROSS JOIN site
    LEFT JOIN push_reminder_state st ON st.user_id = u.id
    WHERE u.last_daily_bonus = site.today - 1
      AND NOT COALESCE(u.is_banned, FALSE)
      AND st.paused_at IS NULL
      AND st.last_sent_on IS DISTINCT FROM site.today
      AND NOW() >= site.day_start + INTERVAL '{MIN_HOURS_INTO_SITE_DAY} hours'
      AND EXISTS (
          SELECT 1 FROM push_subscriptions device
          WHERE device.user_id = u.id AND device.notify_reminders
            AND EXTRACT(HOUR FROM NOW() AT TIME ZONE COALESCE(device.timezone, '{SITE_TIME_ZONE}'))
                BETWEEN {LOCAL_SEND_HOURS[0]} AND {LOCAL_SEND_HOURS[1]}
      )
    ORDER BY u.id
    LIMIT {BATCH_LIMIT}
"""

# The winner of this statement is the one process that sends today's reminder to this account.
CLAIM_SQL = """
    INSERT INTO push_reminder_state AS state (user_id, last_sent_on, unanswered)
    VALUES (%(user_id)s, %(today)s, %(unanswered)s)
    ON CONFLICT (user_id) DO UPDATE SET last_sent_on = EXCLUDED.last_sent_on, unanswered = EXCLUDED.unanswered
    WHERE state.last_sent_on IS DISTINCT FROM EXCLUDED.last_sent_on AND state.paused_at IS NULL
    RETURNING user_id
"""

PAUSE_SQL = "UPDATE push_reminder_state SET paused_at = NOW() WHERE user_id = %s AND paused_at IS NULL"

DEVICES_SQL = "SELECT endpoint, p256dh, auth, mute_token FROM push_subscriptions WHERE user_id = %s AND notify_reminders"


def next_bonus_amount(streak: int) -> int:
    """What the next claim pays for someone on `streak` days (same rule as claim_daily_bonus in the database)."""
    return min(30 + max(streak, 0) * 10, 50)


def build_reminder(streak: int, site_url: str, api_url: str, mute_token: str) -> dict:
    """The reminder for one device; `mute_token` is that device's, for its Turn off button."""
    amount = next_bonus_amount(streak)
    open_url = site_url.rstrip("/") + "/?push=reminders"
    return {
        "notification": {
            "title": "Your daily bonus is waiting",
            "body": f"Claim +{amount} credits today to keep your {streak}-day streak going."
                    if streak > 0 else f"Claim +{amount} credits today.",
            "tag": "daily-reminder",
            "renotify": False,
            "actions": [{"action": "mute", "title": "Turn off reminders"}],
            "data": {
                "url": open_url,
                "category": "reminders",      # the site shows a one-tap "turn these off" bar when it is opened by one
                "onActionClick": tap_actions(open_url, mute_link(api_url, mute_token, "reminders")),
            },
        }
    }


def reminders_enabled() -> bool:
    return os.environ.get("PUSH_REMINDERS_ENABLED", "0") == "1"


def dry_run() -> bool:
    return os.environ.get("PUSH_REMINDERS_DRY_RUN", "0") == "1"


async def send_due_reminders(pool, send_webpush: SendWebPush, site_url: str, api_url: str, *, only_count: bool = False) -> dict:
    """One round. Returns counts: due, sent (accounts), devices (pushes delivered), paused."""
    counts = {"due": 0, "sent": 0, "devices": 0, "paused": 0}
    to_send = []
    async with pool.connection() as aconn:
        async with aconn.cursor() as acur:
            await acur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
            await acur.execute("SELECT pg_try_advisory_xact_lock(%s)", (_LOCK_KEY,))
            locked = await acur.fetchone()
            if not locked or not locked[0]:
                await aconn.rollback()
                return counts
            await acur.execute(CANDIDATES_SQL)
            candidates = await acur.fetchall()
            counts["due"] = len(candidates)
            if only_count:
                await aconn.rollback()
                return counts
            for user_id, streak, today, last_sent_on, unanswered, answered_last, seconds_left in candidates:
                still_unanswered = 0 if (last_sent_on is None or answered_last) else unanswered
                if still_unanswered >= MAX_UNANSWERED:
                    await acur.execute(PAUSE_SQL, (user_id,))
                    counts["paused"] += 1
                    continue
                await acur.execute(CLAIM_SQL, {"user_id": user_id, "today": today, "unanswered": still_unanswered + 1})
                if await acur.fetchone() is None:
                    continue                      # another process has it, or it was paused meanwhile
                await acur.execute(DEVICES_SQL, (user_id,))
                to_send.append((streak, seconds_left, await acur.fetchall()))
            # Commit the claims before sending: a crash mid-send must not lead to a second reminder.
            await aconn.commit()
    for streak, seconds_left, devices in to_send:
        delivered = 0
        for endpoint, p256dh, auth, mute_token in devices:
            try:
                payload = build_reminder(streak, site_url, api_url, mute_token)
                if await send_webpush(endpoint, p256dh, auth, payload, ttl=seconds_left):
                    delivered += 1
            except Exception as error:
                logger.warning("push_reminder_send_failed error=%s", error)
        counts["sent"] += 1
        counts["devices"] += delivered
    return counts


async def push_reminder_task(pool_getter: Callable[[], Any], send_webpush: SendWebPush, site_url: str, api_url: str) -> None:
    await asyncio.sleep(FIRST_CHECK_DELAY_SECONDS)
    announced_off = False
    while True:
        try:
            pool = pool_getter()
            if not reminders_enabled():
                if not announced_off:
                    logger.info("push_reminders_off (set PUSH_REMINDERS_ENABLED=1 to send them)")
                    announced_off = True
            elif pool is not None:
                counts = await send_due_reminders(pool, send_webpush, site_url, api_url, only_count=dry_run())
                if counts["due"] or counts["paused"]:
                    logger.info("push_reminders%s due=%s sent=%s devices=%s paused=%s", "_dry_run" if dry_run() else "",
                                counts["due"], counts["sent"], counts["devices"], counts["paused"])
        except Exception as error:
            # Includes the tables not existing yet; try again at the next round.
            logger.warning("push_reminders_failed error=%s", error)
        await asyncio.sleep(CHECK_INTERVAL_SECONDS)
