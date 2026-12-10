"""Bounded, authenticated browser-history diagnostics; never accept user content."""
import json
import logging
import math
import re
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response


logger = logging.getLogger("mobians.history_diagnostics")
MAX_BODY_BYTES = 8192
OPERATIONS = frozenset({
    "db.open", "db.read", "db.write", "db.reopen", "db.closed", "db.versionchange",
    "history.load", "history.save", "history.favorite", "history.sync",
    "history.sync.status", "history.sync.upload", "history.sync.metadata",
    "history.sync.blobs", "history.sync.favorite", "history.sync.remove",
    "generation.save", "generation.recover",
})
ERROR_MESSAGES = {
    "QuotaExceededError": "Browser storage quota exceeded.",
    "InvalidStateError": "Browser database connection is not usable.",
    "TransactionInactiveError": "Browser database transaction is inactive.",
    "AbortError": "Browser database operation was aborted.",
    "UnknownError": "Browser storage operation failed for an unknown reason.",
    "NotReadableError": "Browser storage could not be read.",
    "BlockedError": "Another browser tab is blocking a database upgrade.",
    "VersionError": "Browser database version does not match.",
    "NotFoundError": "Browser database or object store was not found.",
    "ConstraintError": "Browser database record conflicts with an existing record.",
    "DataError": "Browser database record has an invalid key.",
    "DataCloneError": "Browser database could not copy the record.",
    "SecurityError": "Browser storage access was denied.",
    "NotAllowedError": "Browser denied access to this operation.",
    "NotSupportedError": "This browser does not support local image history.",
    "TimeoutError": "Operation timed out.",
    "NetworkError": "Network request failed.",
    "HttpErrorResponse": "History API request failed.",
    "Error": "History operation failed.",
}
NUMBER_LIMITS = {
    "dbVersion": 100000, "imageCount": 10000000, "favoriteCount": 10000000,
    "cloudCount": 10000000, "unsavedCount": 100000, "requestedCount": 100000,
    "savedCount": 100000, "attempt": 1000, "httpStatus": 599,
    "requestDurationMs": 600000, "retryCount": 10,
}


def _number(value, maximum):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 0 <= value <= maximum and math.isfinite(value):
            return value
    return None


def _safe_browser_string(value, limit):
    # These fields describe the browser, not arbitrary exception text or locations.
    if not isinstance(value, str) or len(value) > limit:
        return None
    if any(marker in value.lower() for marker in ("://", "data:", "blob:", "bearer ", "token=", "@")):
        return None
    return "".join(c for c in value if c.isprintable())


def sanitize_report(body):
    """Drop all unrecognized keys; rebuild messages from a fixed error-name map."""
    if not isinstance(body, dict) or not isinstance(body.get("operation"), str) or body["operation"] not in OPERATIONS:
        raise HTTPException(400, "Unsupported history diagnostic")
    try:
        event_id, session_id = str(UUID(body["eventId"])), str(UUID(body["sessionId"]))
    except (KeyError, ValueError, TypeError, AttributeError):
        raise HTTPException(400, "Invalid diagnostic identifier") from None
    error = body.get("error") if isinstance(body.get("error"), dict) else {}
    error_name = error.get("name") if isinstance(error.get("name"), str) else "Error"
    if error_name not in ERROR_MESSAGES:
        error_name = "Error"
    details = {"schemaVersion": 1, "error": {"name": error_name, "message": ERROR_MESSAGES[error_name]}}
    context = body.get("context") if isinstance(body.get("context"), dict) else {}
    safe_context = {}
    for key, maximum in NUMBER_LIMITS.items():
        value = _number(context.get(key), maximum)
        if value is not None:
            safe_context[key] = value
    if context.get("dbState") in ("open", "closed", "opening", "unavailable", "unknown"):
        safe_context["dbState"] = context["dbState"]
    if isinstance(context.get("syncEnabled"), bool):
        safe_context["syncEnabled"] = context["syncEnabled"]
    for key in ("serviceWorkerBypassed", "includeBlobs", "recovered", "backgroundedDuringRequest", "offlineDuringRequest"):
        if isinstance(context.get(key), bool):
            safe_context[key] = context[key]
    request_id = context.get("requestId")
    if isinstance(request_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{8,64}", request_id):
        safe_context["requestId"] = request_id
    if context.get("requestMethod") in ("GET", "POST", "PATCH", "DELETE"):
        safe_context["requestMethod"] = context["requestMethod"]
    if context.get("responseSource") in ("api", "network", "gateway-or-network"):
        safe_context["responseSource"] = context["responseSource"]
    details["context"] = safe_context
    browser = body.get("browser") if isinstance(body.get("browser"), dict) else {}
    safe_browser = {}
    for key, limit in (("userAgent", 512), ("platform", 64), ("language", 32)):
        value = _safe_browser_string(browser.get(key), limit)
        if value is not None:
            safe_browser[key] = value
    for key in ("online", "indexedDBAvailable", "localStorageAvailable", "serviceWorkerControlled", "standalone"):
        if isinstance(browser.get(key), bool):
            safe_browser[key] = browser[key]
    for key in ("viewportWidth", "viewportHeight", "deviceMemory", "hardwareConcurrency"):
        value = _number(browser.get(key), 100000)
        if value is not None:
            safe_browser[key] = value
    if browser.get("visibility") in ("visible", "hidden", "prerender"):
        safe_browser["visibility"] = browser["visibility"]
    if browser.get("serviceWorkerState") in ("installing", "installed", "activating", "activated", "redundant", "none", "unknown"):
        safe_browser["serviceWorkerState"] = browser["serviceWorkerState"]
    details["browser"] = safe_browser
    storage = body.get("storage") if isinstance(body.get("storage"), dict) else {}
    safe_storage = {}
    for key in ("usage", "quota"):
        value = _number(storage.get(key), 10 ** 16)
        if value is not None:
            safe_storage[key] = value
    if isinstance(storage.get("persisted"), bool):
        safe_storage["persisted"] = storage["persisted"]
    details["storage"] = safe_storage
    build = body.get("build")
    if isinstance(build, str):
        if re.fullmatch(r"main(?:[-.][A-Za-z0-9_-]{1,80})?\.js", build):
            details["build"] = build
    return event_id, session_id, body["operation"], error_name, details


def register_history_diagnostic_routes(app, *, db_connection, require_auth_dep, require_admin_dep):
    router = APIRouter()

    @router.post("/history/diagnostics", status_code=202)
    async def record_history_diagnostic(request: Request, user: dict = Depends(require_auth_dep)):
        # Stream limit also covers clients that omit or falsify Content-Length.
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_BODY_BYTES:
                raise HTTPException(413, "Diagnostic is too large")
            raw.extend(chunk)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise HTTPException(400, "Invalid diagnostic") from None
        event_id, session_id, operation, error_name, details = sanitize_report(body)
        user_id = user["user_id"]
        try:
            async with db_connection("history.diagnostics.record") as connection:
                async with connection.cursor() as cursor:
                    # The transaction lock makes the cap reliable across API workers.
                    await cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("history-diagnostic:" + user_id,))
                    await cursor.execute("""
                        SELECT COUNT(*) FILTER (WHERE received_at > NOW() - INTERVAL '10 minutes'), COUNT(*)
                        FROM user_history_diagnostics
                        WHERE user_id = %s AND received_at > NOW() - INTERVAL '1 day'
                    """, (user_id,))
                    counts = await cursor.fetchone()
                    if counts and (counts[0] >= 20 or counts[1] >= 100):
                        raise HTTPException(429, "Diagnostic limit reached", headers={"Retry-After": "600"})
                    await cursor.execute("""
                        INSERT INTO user_history_diagnostics (user_id, event_id, session_id, operation, error_name, details)
                        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (user_id, event_id) DO NOTHING
                    """, (user_id, event_id, session_id, operation, error_name, json.dumps(details)))
                    # Bound cleanup work per request; schedule the migration's daily purge as well.
                    await cursor.execute("""
                        DELETE FROM user_history_diagnostics WHERE id IN (
                            SELECT id FROM user_history_diagnostics
                            WHERE received_at < NOW() - INTERVAL '30 days'
                            ORDER BY received_at LIMIT 500
                        )
                    """)
                await connection.commit()
        except HTTPException:
            raise
        except Exception as error:
            # DB failures must not log request content or auth tokens.
            logger.warning("history_diagnostic_unavailable error_type=%s", type(error).__name__)
            raise HTTPException(503, "Diagnostics temporarily unavailable") from None
        return {"accepted": True}

    @router.get("/admin/history/diagnostics")
    async def get_history_diagnostics(
        response: Response,
        user_id: UUID | None = None, before_id: int | None = Query(None, ge=1),
        limit: int = Query(50, ge=1, le=100), user: dict = Depends(require_admin_dep),
    ):
        async with db_connection("history.diagnostics.read") as connection:
            async with connection.cursor() as cursor:
                await cursor.execute("""
                    SELECT id, user_id, session_id, operation, error_name, details, received_at
                    FROM user_history_diagnostics
                    WHERE received_at >= NOW() - INTERVAL '30 days'
                      AND (%s::uuid IS NULL OR user_id = %s::uuid)
                      AND (%s::bigint IS NULL OR id < %s::bigint)
                    ORDER BY id DESC LIMIT %s
                """, (str(user_id) if user_id else None, str(user_id) if user_id else None, before_id, before_id, limit))
                rows = await cursor.fetchall()
        response.headers["Cache-Control"] = "no-store"
        return {"reports": [dict(zip(("id", "userId", "sessionId", "operation", "errorName", "details", "receivedAt"), row)) for row in rows]}

    app.include_router(router)
