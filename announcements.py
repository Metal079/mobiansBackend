""""What's new": posts an admin writes, shown on the site, optionally pushed and posted to Discord.

Posts have a plain-text body for notifications and optionally HTML source for the site's formatted view.

Pushing is deliberately hard to overdo: it only happens when the admin ticks it for a post, it is refused if
another news push went out in the last 72 hours, it reaches only devices that switched "news" on, each device
gets a given post at most once, and only between 09:00 and 21:59 on the device's own clock. Every news push
carries a "Turn off news" button.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from typing import Any, Awaitable, Callable, Optional
from uuid import UUID, uuid4

import aiohttp
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.datastructures import UploadFile

from growth_tracking import clean_client_id
from push_preferences import mute_link, tap_actions

logger = logging.getLogger(__name__)

SITE_TIME_ZONE = "America/Chicago"            # used for devices that never reported their zone
MIN_HOURS_BETWEEN_NEWS_PUSHES = 72
PUSH_FRESH_FOR_DAYS = 3                       # a post older than this is no longer pushed to late devices
LOCAL_SEND_HOURS = (9, 21)                    # 09:00 to 21:59 on the device's clock
DELIVERY_INTERVAL_SECONDS = 10 * 60
FIRST_DELIVERY_DELAY_SECONDS = 150
BATCH_LIMIT = 200
MAX_TITLE, MAX_BODY, MAX_LINK, MAX_LINK_LABEL = 120, 4000, 500, 60
PUSH_BODY_CHARS = 140
DISCORD_WEBHOOK_ENV = "DISCORD_ANNOUNCE_WEBHOOK_URL"

SendWebPush = Callable[..., Awaitable[bool]]

_FIELDS = "id, title, body, link_url, link_label, status, published_at, send_push, post_to_discord, discord_posted_at, created_at, updated_at, body_html"


def _row_to_post(row, *, admin: bool) -> dict:
    post = {"id": row[0], "title": row[1], "body": row[2], "link_url": row[3], "link_label": row[4],
            "published_at": row[6].isoformat() if row[6] else None}
    if row[12] is not None:
        post["body_html"] = row[12]
    if admin:
        post.update({"status": row[5], "send_push": row[7], "post_to_discord": row[8],
                     "discord_posted_at": row[9].isoformat() if row[9] else None,
                     "created_at": row[10].isoformat() if row[10] else None,
                     "updated_at": row[11].isoformat() if row[11] else None})
    return post


def clean_post(raw: Any, *, partial: bool = False) -> dict:
    """Validate what the admin typed. Raises HTTPException(400) with a message the admin screen can show."""
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="Expected a post.")
    cleaned: dict = {}

    def text(name: str, limit: int, *, required: bool) -> None:
        if name not in raw and partial:
            return
        value = raw.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            if required:
                raise HTTPException(status_code=400, detail=f"The {name.replace('_', ' ')} cannot be empty.")
            cleaned[name] = None
            return
        if not isinstance(value, str):
            raise HTTPException(status_code=400, detail=f"The {name.replace('_', ' ')} must be text.")
        value = value.strip()
        if len(value) > limit:
            raise HTTPException(status_code=400, detail=f"The {name.replace('_', ' ')} can be at most {limit:,} characters.")
        cleaned[name] = value

    text("title", MAX_TITLE, required=True)
    text("body", MAX_BODY, required=True)
    if "body_html" in raw:
        text("body_html", 64000, required=False)
        if cleaned["body_html"] and "body" not in cleaned:
            raise HTTPException(status_code=400, detail="Include the plain-text body when updating HTML.")
    elif partial and "body" in cleaned:
        cleaned["body_html"] = None
    text("link_url", MAX_LINK, required=False)
    text("link_label", MAX_LINK_LABEL, required=False)
    link = cleaned.get("link_url")
    if link and not (link.startswith("https://") or (link.startswith("/") and not link.startswith("//"))):
        raise HTTPException(status_code=400, detail="The link must start with https:// or be a page of this site (starting with /).")
    return cleaned


def _encode_post_image(data: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 24_000_000:
                raise HTTPException(400, "Choose an image of 24 megapixels or less.")
            image.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
            resized = ImageOps.exif_transpose(image).convert("RGBA")
            output = io.BytesIO()
            resized.save(output, "WEBP", quality=88)
            return output.getvalue()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Choose a valid PNG, JPEG, or WebP image.")


async def _read_draft(request: Request, *, partial: bool = False) -> tuple[dict, dict]:
    """Old clients send JSON. The visual editor includes new files with the same draft in one transaction."""
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        try:
            return clean_post(await request.json(), partial=partial), {}
        except ValueError:
            raise HTTPException(400, "Expected a JSON post.")
    images = {}
    total = 0
    async with request.form(max_files=8, max_fields=1) as fields:
        try:
            post = clean_post(json.loads(fields["post"]), partial=partial)
        except (KeyError, TypeError, ValueError):
            raise HTTPException(400, "Expected a post with the images.")
        for key, upload in fields.multi_items():
            if key == "post":
                continue
            try:
                path = f"/announcement-images/{UUID(key)}"
            except ValueError:
                raise HTTPException(400, "Invalid image attachment.")
            if not isinstance(upload, UploadFile) or path not in (post.get("body_html") or ""):
                raise HTTPException(400, "The image must appear in the post.")
            data = await upload.read(10 * 1024 * 1024 + 1)
            total += len(data)
            if len(data) > 10 * 1024 * 1024 or total > 24 * 1024 * 1024:
                raise HTTPException(413, "Choose images under 10 MB each and 24 MB combined.")
            image_id = uuid4()
            images[image_id] = await asyncio.to_thread(_encode_post_image, data)
            post["body_html"] = post["body_html"].replace(path, f"/announcement-images/{image_id}")
    return post, images


async def _save_images(cursor, post_id, images):
    for image_id, data in images.items():
        await cursor.execute("INSERT INTO announcement_images (id, post_id, image_data) VALUES (%s, %s, %s)",
                             (image_id, post_id, data))


def build_news_push(post_id: int, title: str, body: str, site_url: str, api_url: str, mute_token: str) -> dict:
    """The news push for one device; `mute_token` is that device's, for its Turn off button."""
    open_url = site_url.rstrip("/") + f"/?push=news&news={post_id}"   # the site counts the tap for this post
    summary = " ".join(body.split())
    if len(summary) > PUSH_BODY_CHARS:
        summary = summary[:PUSH_BODY_CHARS - 1].rstrip() + "…"
    return {
        "notification": {
            "title": title,
            "body": summary,
            "tag": "news",
            "renotify": False,
            "actions": [{"action": "mute", "title": "Turn off news"}],
            "data": {
                "url": open_url,
                "category": "news",
                "announcementId": post_id,
                "onActionClick": tap_actions(open_url, mute_link(api_url, mute_token, "news")),
            },
        }
    }


def build_discord_message(title: str, body: str, link_url: Optional[str], site_url: str) -> dict:
    link = link_url
    if link and link.startswith("/"):
        link = site_url.rstrip("/") + link
    content = f"**{title}**\n{body}" + (f"\n{link}" if link else "")
    # Never let a post ping @everyone, a role or a person, whatever the text contains.
    return {"content": content[:2000], "allowed_mentions": {"parse": []}}


async def post_to_discord(webhook_url: str, message: dict) -> bool:
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            async with http.post(webhook_url, json=message) as response:
                if response.status >= 300:
                    logger.warning("announcement_discord_rejected status=%s", response.status)
                return response.status < 300
    except Exception as error:
        logger.warning("announcement_discord_failed error=%s", error)
        return False


# The newest post that asked for a push and is still fresh.
PUSHABLE_SQL = f"""
    SELECT id, title, body FROM announcements
    WHERE status = 'published' AND send_push AND published_at > NOW() - INTERVAL '{PUSH_FRESH_FOR_DAYS} days'
    ORDER BY id DESC LIMIT 1
"""

# Marking the device first is what makes delivery at-most-once, across processes and restarts.
CLAIM_DEVICES_SQL = f"""
    UPDATE push_subscriptions SET last_news_id = %(id)s
    WHERE id IN (
        SELECT id FROM push_subscriptions
        WHERE notify_news AND COALESCE(last_news_id, 0) < %(id)s
          AND EXTRACT(HOUR FROM NOW() AT TIME ZONE COALESCE(timezone, '{SITE_TIME_ZONE}'))
              BETWEEN {LOCAL_SEND_HOURS[0]} AND {LOCAL_SEND_HOURS[1]}
        ORDER BY id LIMIT {BATCH_LIMIT}
        FOR UPDATE SKIP LOCKED
    )
    RETURNING endpoint, p256dh, auth, mute_token
"""


async def deliver_news_pushes(pool, send_webpush: SendWebPush, site_url: str, api_url: str) -> int:
    """Send the current pushable post to devices that want news and have not had it. Returns pushes delivered."""
    delivered = 0
    while True:
        async with pool.connection() as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(PUSHABLE_SQL)
                post = await acur.fetchone()
                if post is None:
                    await aconn.rollback()
                    return delivered
                await acur.execute(CLAIM_DEVICES_SQL, {"id": post[0]})
                devices = await acur.fetchall()
                await aconn.commit()
        if not devices:
            return delivered
        for endpoint, p256dh, auth, mute_token in devices:
            try:
                payload = build_news_push(post[0], post[1], post[2], site_url, api_url, mute_token)
                if await send_webpush(endpoint, p256dh, auth, payload, ttl=6 * 60 * 60):
                    delivered += 1
            except Exception as error:
                logger.warning("announcement_push_failed error=%s", error)
        if len(devices) < BATCH_LIMIT:
            return delivered


async def news_push_task(pool_getter: Callable[[], Any], send_webpush: SendWebPush, site_url: str, api_url: str) -> None:
    await asyncio.sleep(FIRST_DELIVERY_DELAY_SECONDS)
    while True:
        try:
            pool = pool_getter()
            if pool is not None:
                delivered = await deliver_news_pushes(pool, send_webpush, site_url, api_url)
                if delivered:
                    logger.info("announcement_pushes_delivered count=%s", delivered)
        except Exception as error:
            # Includes the tables not existing yet; try again at the next round.
            logger.warning("announcement_push_round_failed error=%s", error)
        await asyncio.sleep(DELIVERY_INTERVAL_SECONDS)


# --- Who interacted with a post (migrations/077_announcement_events.sql) ---
# Each person counts once per post and kind: their account when signed in, otherwise their browser's own id.

EVENT_KINDS = ("view", "link", "push_tap")

RECORD_EVENT_SQL = """
    INSERT INTO announcement_events (announcement_id, kind, viewer, signed_in)
    SELECT id, %s, %s, %s FROM announcements WHERE id = %s AND status = 'published'
    ON CONFLICT DO NOTHING
"""

EVENT_COUNTS_SQL = """
    SELECT announcement_id, kind, COUNT(*), COUNT(*) FILTER (WHERE signed_in)
    FROM announcement_events WHERE announcement_id = ANY(%s) GROUP BY announcement_id, kind
"""


def event_viewer(user: Optional[dict], client_id: Any) -> Optional[tuple[str, bool]]:
    """Who to count: (viewer key, signed in), or None when there is no one to count."""
    if user and user.get("user_id"):
        return f"u:{user['user_id']}", True
    browser = clean_client_id(client_id)
    return (f"b:{browser}", False) if browser else None


def empty_stats() -> dict:
    return {"views": 0, "views_signed_in": 0, "link_clicks": 0, "push_taps": 0}


def stats_from_counts(rows) -> dict[int, dict]:
    stats: dict[int, dict] = {}
    for post_id, kind, people, signed_in in rows:
        entry = stats.setdefault(post_id, empty_stats())
        if kind == "view":
            entry["views"], entry["views_signed_in"] = people, signed_in
        elif kind == "link":
            entry["link_clicks"] = people
        elif kind == "push_tap":
            entry["push_taps"] = people
    return stats


async def _no_user() -> None:
    return None


def register_announcement_routes(app, *, db_connection, require_admin_dep, site_url: str,
                                 get_current_user_dep: Callable[..., Any] = _no_user) -> None:
    router = APIRouter()

    @router.post("/announcements/{post_id}/events", status_code=204)
    async def record_announcement_event(post_id: int, payload: dict, user: Optional[dict] = Depends(get_current_user_dep)):
        """Count one person seeing a post, clicking its button or tapping its notification. Repeats change nothing."""
        kind = (payload or {}).get("kind")
        if kind not in EVENT_KINDS:
            raise HTTPException(400, "Unknown event.")
        viewer = event_viewer(user, (payload or {}).get("client_id"))
        if viewer is None:
            raise HTTPException(400, "Nobody to count.")
        async with db_connection("announcements.event") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(RECORD_EVENT_SQL, (kind, viewer[0], viewer[1], post_id))
                await aconn.commit()
        return Response(status_code=204)

    @router.get("/announcement-images/{image_id}")
    async def announcement_image(image_id: UUID):
        async with db_connection("announcements.image") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute("SELECT image_data FROM announcement_images WHERE id = %s", (image_id,))
                row = await acur.fetchone()
        if row is None:
            raise HTTPException(404, "Image not found.")
        return Response(bytes(row[0]), media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})

    @router.get("/announcements")
    async def list_announcements(limit: int = 20):
        """Published posts, newest first. Public and cacheable: it is the same for everyone."""
        limit = max(1, min(limit, 50))
        async with db_connection("announcements.list") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(
                    f"SELECT {_FIELDS} FROM announcements WHERE status = 'published' ORDER BY published_at DESC, id DESC LIMIT %s",
                    (limit,))
                rows = await acur.fetchall()
        return JSONResponse(content={"announcements": [_row_to_post(row, admin=False) for row in rows]},
                            headers={"Cache-Control": "public, max-age=300"})

    @router.get("/admin/announcements")
    async def admin_list_announcements(user: dict = Depends(require_admin_dep)):
        async with db_connection("announcements.admin_list") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(f"SELECT {_FIELDS} FROM announcements ORDER BY id DESC LIMIT 200")
                rows = await acur.fetchall()
                await acur.execute("SELECT COUNT(*) FROM push_subscriptions WHERE notify_news")
                news_devices = (await acur.fetchone())[0]
                try:
                    await acur.execute(EVENT_COUNTS_SQL, ([row[0] for row in rows],))
                    stats = stats_from_counts(await acur.fetchall())
                except Exception as error:
                    # Before migration 077 the list still works, just without counts.
                    logger.warning("announcement_counts_unavailable error=%s", error)
                    await aconn.rollback()
                    stats = None
        posts = [_row_to_post(row, admin=True) for row in rows]
        for post in posts:
            post["stats"] = None if stats is None else stats.get(post["id"], empty_stats())
        return {"announcements": posts, "news_devices": news_devices,
                "discord_configured": bool(os.environ.get(DISCORD_WEBHOOK_ENV))}

    @router.post("/admin/announcements")
    async def admin_create_announcement(request: Request, user: dict = Depends(require_admin_dep)):
        post, images = await _read_draft(request)
        async with db_connection("announcements.create") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(
                    f"INSERT INTO announcements (title, body, link_url, link_label, created_by, body_html) VALUES (%s, %s, %s, %s, %s, %s) RETURNING {_FIELDS}",
                    (post["title"], post["body"], post.get("link_url"), post.get("link_label"), user["user_id"], post.get("body_html")))
                row = await acur.fetchone()
                await _save_images(acur, row[0], images)
                await aconn.commit()
        return {"announcement": _row_to_post(row, admin=True)}

    @router.patch("/admin/announcements/{post_id}")
    async def admin_update_announcement(post_id: int, request: Request, user: dict = Depends(require_admin_dep)):
        changes, images = await _read_draft(request, partial=True)
        if not changes:
            raise HTTPException(status_code=400, detail="Nothing to change.")
        assignments = ", ".join(f"{name} = %s" for name in changes)
        async with db_connection("announcements.update") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(
                    f"UPDATE announcements SET {assignments}, updated_at = NOW() WHERE id = %s RETURNING {_FIELDS}",
                    (*changes.values(), post_id))
                row = await acur.fetchone()
                if row and "body_html" in changes:
                    await _save_images(acur, post_id, images)
                    await acur.execute("DELETE FROM announcement_images WHERE post_id = %s "
                                       "AND strpos(%s, '/announcement-images/' || id::text) = 0",
                                       (post_id, changes["body_html"] or ""))
                await aconn.commit()
        if row is None:
            raise HTTPException(status_code=404, detail="That post no longer exists.")
        return {"announcement": _row_to_post(row, admin=True)}

    @router.post("/admin/announcements/{post_id}/publish")
    async def admin_publish_announcement(post_id: int, payload: dict, user: dict = Depends(require_admin_dep)):
        """Make a post visible on the site; optionally push it and post it to Discord (each only once)."""
        send_push = (payload or {}).get("send_push") is True
        to_discord = (payload or {}).get("post_to_discord") is True
        webhook_url = os.environ.get(DISCORD_WEBHOOK_ENV)
        async with db_connection("announcements.publish") as aconn:
            async with aconn.cursor() as acur:
                if send_push:
                    await acur.execute(
                        f"SELECT title FROM announcements WHERE send_push AND status = 'published' AND id <> %s "
                        f"AND published_at > NOW() - INTERVAL '{MIN_HOURS_BETWEEN_NEWS_PUSHES} hours' ORDER BY published_at DESC LIMIT 1",
                        (post_id,))
                    recent = await acur.fetchone()
                    if recent:
                        raise HTTPException(status_code=409, detail=(
                            f"\"{recent[0]}\" was pushed less than {MIN_HOURS_BETWEEN_NEWS_PUSHES} hours ago. "
                            "Publish this one without a push, or wait, so subscribers are not flooded."))
                await acur.execute(
                    f"UPDATE announcements SET status = 'published', published_at = COALESCE(published_at, NOW()), "
                    f"send_push = send_push OR %s, post_to_discord = post_to_discord OR %s, updated_at = NOW() "
                    f"WHERE id = %s RETURNING {_FIELDS}",
                    (send_push, to_discord, post_id))
                row = await acur.fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail="That post no longer exists.")
                discord = "not_requested"
                claimed = False
                if to_discord:
                    if not webhook_url:
                        discord = "not_configured"
                    elif row[9] is not None:
                        discord = "already_posted"
                    else:
                        # Claim it before calling Discord so a double click cannot post twice.
                        await acur.execute(
                            "UPDATE announcements SET discord_posted_at = NOW() WHERE id = %s AND discord_posted_at IS NULL RETURNING id",
                            (post_id,))
                        claimed = await acur.fetchone() is not None
                        discord = "posting" if claimed else "already_posted"
                await aconn.commit()
        if claimed:
            ok = await post_to_discord(webhook_url, build_discord_message(row[1], row[2], row[3], site_url))
            discord = "posted" if ok else "failed"
            if not ok:
                async with db_connection("announcements.discord_failed") as aconn:
                    async with aconn.cursor() as acur:
                        await acur.execute("UPDATE announcements SET discord_posted_at = NULL WHERE id = %s", (post_id,))
                        await aconn.commit()
        post = _row_to_post(row, admin=True)
        if discord == "posted":
            post["discord_posted_at"] = "just now"
        return {"announcement": post, "discord": discord,
                "push": "queued" if send_push else "not_requested"}

    @router.post("/admin/announcements/{post_id}/archive")
    async def admin_archive_announcement(post_id: int, user: dict = Depends(require_admin_dep)):
        """Take a post off the site without deleting it."""
        async with db_connection("announcements.archive") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(
                    f"UPDATE announcements SET status = 'archived', updated_at = NOW() WHERE id = %s RETURNING {_FIELDS}", (post_id,))
                row = await acur.fetchone()
                await aconn.commit()
        if row is None:
            raise HTTPException(status_code=404, detail="That post no longer exists.")
        return {"announcement": _row_to_post(row, admin=True)}

    @router.delete("/admin/announcements/{post_id}")
    async def admin_delete_announcement(post_id: int, user: dict = Depends(require_admin_dep)):
        async with db_connection("announcements.delete") as aconn:
            async with aconn.cursor() as acur:
                await acur.execute("DELETE FROM announcements WHERE id = %s RETURNING id", (post_id,))
                deleted = await acur.fetchone()
                await aconn.commit()
        if deleted is None:
            raise HTTPException(status_code=404, detail="That post no longer exists.")
        return {"status": "deleted"}

    app.include_router(router)
