"""Authenticated extension booking with authoritative prices and idempotent debits."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
from typing import Any
from uuid import UUID, uuid4

from fastapi import Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
import aiohttp
from psycopg.rows import dict_row

import video_generation as api
from video_core import (VIDEO_MAX_FRAME_BYTES, VIDEO_MAX_REFERENCE_TOTAL_BYTES, VideoInputError,
                        normalize_prompt, normalize_video_frame, watermark_video_frame)
from video_extension_core import (EXTENSION_CONTEXT_FRAMES, EXTENSION_FPS, EXTENSION_MAX_BYTES,
    EXTENSION_MAX_SECONDS, EXTENSION_PRICING_VERSION, ExtensionMedia, extension_dimensions,
    extension_quote, normalize_uploaded_extension)

_normalizers = asyncio.Semaphore(2)


def _uuid(value: str, label: str) -> str:
    try:
        return str(UUID(value))
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(400, f"{label} is invalid.") from exc


def _source_info(row: dict) -> ExtensionMedia:
    if row["status"] != "completed" or not row.get("output_filename"):
        raise HTTPException(400, "Choose a completed video or animated GIF to extend.")
    if row.get("expires_at") and row["expires_at"] <= api._utcnow():
        raise HTTPException(410, "The original video has expired. Upload a saved copy to extend it.")
    frames = row.get("output_frame_count")
    if not frames and row.get("generation_mode") != "extend":
        frames = int(row["duration_seconds"]) * EXTENSION_FPS
        frames += (5 - frames) % 17
    if not frames or not EXTENSION_CONTEXT_FRAMES <= frames <= EXTENSION_MAX_SECONDS * EXTENSION_FPS:
        raise HTTPException(400, "Choose a video at least 1.625 seconds long and no longer than 60 seconds.")
    try:
        width, height, _, _ = extension_dimensions(int(row["width"]), int(row["height"]))
    except VideoInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    has_audio = False if row.get("output_format") == "gif" else row.get("output_has_audio")
    return ExtensionMedia(width, height, frames, bool(has_audio if has_audio is not None else not row.get("disable_sound")))


def _price_changed(quote: dict) -> HTTPException:
    return HTTPException(409, detail=dict(code="video_price_changed", quote=quote,
        message=f"The checked price is {quote['credit_cost']} credits. Review it and extend again. No credits were charged."))


async def _existing_request(cur: Any, user_id: str, request_id: str, fingerprint: str) -> dict | None:
    await cur.execute("""
        SELECT q.*, e.request_fingerprint, e.source_frame_count AS extension_source_frame_count,
               e.added_frame_count AS extension_added_frame_count, e.source_job_id
        FROM video_generation_extensions e JOIN video_generation_queue q ON q.id=e.job_id
        WHERE e.user_id=%s AND q.user_id=e.user_id AND e.request_id=%s
        """, (user_id, request_id))
    row = await cur.fetchone()
    if row and row["request_fingerprint"] != fingerprint:
        raise HTTPException(409, "This request was already used with different settings. Start a new extension request.")
    return dict(row) if row else None


async def _check_service(pool: Any) -> None:
    service = api._public_service_payload(await api._fetch_service_state(pool), feature_enabled=api.VIDEO_FEATURE_ENABLED)
    if not service["accepting_jobs"]:
        raise HTTPException(503, service["message"])
    if not service.get("extensions_available"):
        raise HTTPException(503, "Video extensions are temporarily unavailable. Please try again shortly.")


def register_extension_routes(app: Any, *, pool_getter: Any, require_auth_dep: Any, session_getter: Any) -> None:
    @app.post("/video/extensions/gif-preview")
    async def preview_gif(source_video: UploadFile | None = File(None), source_job_id: str | None = Form(None),
                          user: dict = Depends(require_auth_dep)):
        if bool(source_video) == bool(source_job_id):
            raise HTTPException(400, "Choose one uploaded GIF or a saved GIF.")
        if source_video:
            try:
                data = await source_video.read(EXTENSION_MAX_BYTES + 1)
            finally:
                await source_video.close()
        else:
            row = await api._owned_job(pool_getter(), _uuid(source_job_id, "Source video ID"), user["user_id"])
            _source_info(row)
            if row.get("output_format") != "gif":
                raise HTTPException(400, "Choose an animated GIF for this preview.")
            session = session_getter()
            if session is None:
                raise HTTPException(503, "Video storage connection is unavailable.")
            comfy_url = (os.environ.get("COMFYUI_BASE_URL") or "http://127.0.0.1:8188").rstrip("/")
            try:
                async with session.get(f"{comfy_url}/view", params=dict(filename=row["output_filename"],
                        subfolder=row.get("output_subfolder") or "", type=row.get("output_type") or "output"),
                        timeout=aiohttp.ClientTimeout(total=60), allow_redirects=False) as upstream:
                    if upstream.status != 200:
                        raise HTTPException(404 if upstream.status == 404 else 503, "The saved GIF is unavailable. Try uploading a saved copy.")
                    data = bytearray()
                    async for chunk in upstream.content.iter_chunked(256 * 1024):
                        data.extend(chunk)
                        if len(data) > EXTENSION_MAX_BYTES:
                            raise HTTPException(400, "Choose an animated GIF up to 50 MB.")
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                raise HTTPException(503, "The saved GIF could not be loaded. Try again shortly.") from exc
        if len(data) > EXTENSION_MAX_BYTES or data[:6] not in (b'GIF87a', b'GIF89a'):
            raise HTTPException(400, "Choose an animated GIF up to 50 MB.")
        try:
            async with _normalizers:
                normalized = await asyncio.to_thread(normalize_uploaded_extension, bytes(data))
        except VideoInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(normalized.media, media_type="video/mp4", headers={"Cache-Control": "private, no-store"})

    @app.post("/video/extensions/quote")
    async def quote_extension(duration_seconds: int = Form(...), reference_image_count: int = Form(0)):
        try:
            return extension_quote(duration_seconds, reference_image_count)
        except VideoInputError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/video/extensions")
    async def submit_extension(
        prompt: str = Form(...), duration_seconds: int = Form(...), request_id: str = Form(...),
        source_job_id: str | None = Form(None), source_video: UploadFile | None = File(None),
        reference_images: list[UploadFile] | None = File(None),
        audio_prompt: str | None = Form(None), continue_audio: bool = Form(True), seed: int | None = Form(None),
        disable_sound: bool | None = Form(None), output_format: str = Form("video"),
        expected_credit_cost: int | None = Form(None), pricing_version: str | None = Form(None),
        user: dict = Depends(require_auth_dep),
    ):
        pool = pool_getter()
        request_id = _uuid(request_id, "Request ID")
        if bool(source_job_id) == bool(source_video):
            raise HTTPException(400, "Choose one original: a saved video or an uploaded video.")
        source_job_id = _uuid(source_job_id, "Source video ID") if source_job_id else None
        try:
            output_format = str(output_format or "video").strip().lower()
            if output_format not in {"video", "gif"}:
                raise VideoInputError("Output format must be video or gif.")
            # Keep older clients working, while using the same output controls
            # as FL2V/Ref2V for new submissions. GIF always has sound disabled.
            disable_sound = bool((not continue_audio if disable_sound is None else disable_sound) or output_format == "gif")
            continue_audio = not disable_sound
            quote = extension_quote(duration_seconds, len(reference_images or []))
            normalized_prompt, normalized_audio = normalize_prompt(prompt, audio_prompt if continue_audio else None)
            if len(normalized_prompt) > 8000:
                raise VideoInputError("The continuation prompt must be 8000 characters or fewer.")
            if seed is not None and not 0 <= seed <= api.VIDEO_MAX_SEED:
                raise VideoInputError("Seed must be a nonnegative 64-bit integer.")
        except VideoInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        upload = None
        if source_video:
            try:
                upload = await source_video.read(EXTENSION_MAX_BYTES + 1)
            finally:
                await source_video.close()
            if not upload or len(upload) > EXTENSION_MAX_BYTES:
                raise HTTPException(400, "Choose a nonempty video up to 50 MB.")
        reference_data = []
        for image in reference_images or []:
            try:
                data = await image.read(VIDEO_MAX_FRAME_BYTES + 1)
            finally:
                await image.close()
            if not data or len(data) > VIDEO_MAX_FRAME_BYTES:
                raise HTTPException(400, "Each reference image must be nonempty and 15 MB or smaller.")
            reference_data.append(data)
        selection = [
            source_job_id, hashlib.sha256(upload).hexdigest() if upload else None,
            normalized_prompt, normalized_audio, continue_audio, duration_seconds, seed,
        ]
        # Preserve no-reference fingerprints for retries of earlier bookings.
        if reference_data:
            selection.append([hashlib.sha256(data).hexdigest() for data in reference_data])
        if output_format != "video":
            selection.append(dict(output_format=output_format))
        fingerprint = hashlib.sha256(json.dumps(selection, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

        # Replay a committed request before revalidating a source that may since
        # have expired. A retry is the original booking, never another debit.
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                existing = await _existing_request(cur, user["user_id"], request_id, fingerprint)
                if existing:
                    await cur.execute("SELECT credits FROM users WHERE id=%s", (user["user_id"],))
                    balance = await cur.fetchone()
                    return dict(job=api._job_payload(existing), credits_used=existing["credit_cost"],
                                credits_remaining=int(balance["credits"]), idempotent_replay=True)
        await _check_service(pool)
        if expected_credit_cost != quote["credit_cost"] or pricing_version != EXTENSION_PRICING_VERSION:
            raise _price_changed(quote)

        # Avoid expensive normalization for requests that already lack funds or
        # a queue slot. All checks are repeated under locks when booking.
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT credits FROM users WHERE id=%s", (user["user_id"],))
                account = await cur.fetchone()
                if not account:
                    raise HTTPException(404, "User account not found.")
                if account["credits"] < quote["credit_cost"]:
                    raise HTTPException(402, f"You need {quote['credit_cost']} credits to extend this video.")
                await cur.execute("SELECT count(*) AS count FROM video_generation_queue WHERE user_id=%s AND status IN ('pending','processing')", (user["user_id"],))
                if (await cur.fetchone())["count"] >= api.VIDEO_ACTIVE_JOB_LIMIT:
                    raise HTTPException(409, "You already have three unfinished video jobs. Wait for one to finish or cancel a pending job.")

        references = []
        try:
            async with _normalizers:
                for data in reference_data:
                    normalized = await asyncio.to_thread(normalize_video_frame, data)
                    references.append(await asyncio.to_thread(watermark_video_frame, normalized))
                    if sum(len(reference.image_bytes) for reference in references) > VIDEO_MAX_REFERENCE_TOTAL_BYTES:
                        raise VideoInputError("The normalized reference images must total 150 MB or less.")
        except VideoInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        reference_data.clear()
        source_media, thumbnail, thumbnail_mime = None, None, None
        if source_job_id:
            source = await api._owned_job(pool, source_job_id, user["user_id"])
            info = _source_info(source)
            thumbnail, thumbnail_mime = source.get("first_frame_thumbnail"), source.get("first_thumbnail_mime")
        else:
            try:
                async with _normalizers:
                    normalized = await asyncio.to_thread(normalize_uploaded_extension, upload)
                source_media, info = normalized.media, normalized.info
                thumbnail, thumbnail_mime = normalized.thumbnail, normalized.thumbnail_mime
            except VideoInputError as exc:
                raise HTTPException(400, str(exc)) from exc
        upload = None
        job_id = str(uuid4())
        replay = False
        cost = quote["credit_cost"]
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT * FROM video_service_state WHERE id=1 FOR SHARE")
                service_row = await cur.fetchone()
                service = api._public_service_payload(dict(service_row or {}), feature_enabled=api.VIDEO_FEATURE_ENABLED)
                if not service["accepting_jobs"] or not service.get("extensions_available"):
                    raise HTTPException(503, "Video extensions are temporarily unavailable. No credits were charged.")
                await cur.execute("SELECT credits FROM users WHERE id=%s FOR UPDATE", (user["user_id"],))
                account = await cur.fetchone()
                if not account:
                    raise HTTPException(404, "User account not found.")
                existing = await _existing_request(cur, user["user_id"], request_id, fingerprint)
                if existing:
                    job_id, replay = str(existing["id"]), True
                    new_balance = int(account["credits"])
                    cost = int(existing["credit_cost"])
                else:
                    await cur.execute("SELECT count(*) AS count FROM video_generation_queue WHERE user_id=%s AND status IN ('pending','processing')", (user["user_id"],))
                    if (await cur.fetchone())["count"] >= api.VIDEO_ACTIVE_JOB_LIMIT:
                        raise HTTPException(409, "You already have three unfinished video jobs. Wait for one to finish or cancel a pending job.")
                    if account["credits"] < cost:
                        raise HTTPException(402, f"You need {cost} credits to extend this video.")
                    if source_job_id:
                        # Cleanup locks and rechecks this same row. The committed
                        # source relation protects it until the child terminates.
                        await cur.execute("SELECT * FROM video_generation_queue WHERE id=%s AND user_id=%s FOR UPDATE", (source_job_id, user["user_id"]))
                        source = await cur.fetchone()
                        if not source:
                            raise HTTPException(404, "Source video not found.")
                        info = _source_info(dict(source))
                        thumbnail, thumbnail_mime = source.get("first_frame_thumbnail"), source.get("first_thumbnail_mime")
                    new_balance = int(account["credits"]) - cost
                    await cur.execute("UPDATE users SET credits=%s WHERE id=%s", (new_balance, user["user_id"]))
                    await cur.execute("""
                        INSERT INTO video_generation_queue (
                            id,user_id,prompt,audio_prompt,disable_sound,output_format,duration_seconds,aspect_ratio,
                            width,height,seed,first_frame_thumbnail,first_thumbnail_mime,credit_cost,is_dev_job,generation_mode,output_frame_count,reference_image_count
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,'source',%s,%s,%s,%s,%s,%s,%s,'extend',%s,%s)
                        """, (job_id,user["user_id"],normalized_prompt,normalized_audio,disable_sound,output_format,duration_seconds,
                              info.width,info.height,seed if seed is not None else secrets.randbelow(api.VIDEO_MAX_SEED),
                              thumbnail,thumbnail_mime,cost,api.VIDEO_IS_DEV_ENV,info.frames+quote["added_frame_count"],len(references)))
                    for position, reference in enumerate(references):
                        await cur.execute("""INSERT INTO video_generation_references
                            (job_id,kind,position,media,mime_type,use_audio) VALUES (%s,'image',%s,%s,%s,FALSE)""",
                            (job_id,position,reference.image_bytes,reference.mime_type))
                    await cur.execute("""
                        INSERT INTO video_generation_extensions (
                            job_id,user_id,request_id,request_fingerprint,source_job_id,source_media,
                            source_frame_count,source_width,source_height,source_has_audio,added_frame_count,context_frame_count
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        """, (job_id,user["user_id"],request_id,fingerprint,source_job_id,source_media,
                              info.frames,info.width,info.height,info.has_audio,quote["added_frame_count"],quote["context_frame_count"]))
                    await cur.execute("""INSERT INTO credit_transactions (user_id,amount,balance_after,transaction_type,job_id,description)
                        VALUES (%s,%s,%s,'video_generation',%s,%s)""",
                        (user["user_id"],-cost,new_balance,job_id,f"MiniMax H3 video extension - about {duration_seconds} seconds added"))
            await conn.commit()
        row = await api._owned_job(pool, job_id, user["user_id"])
        return dict(job=api._job_payload(row, await api._queue_positions(pool)), credits_used=cost,
                    credits_remaining=new_balance, idempotent_replay=replay)
