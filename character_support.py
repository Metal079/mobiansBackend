"""Search, retry handling and operational usage for private characters."""
import base64
import hashlib
import json
import re
from datetime import datetime
import math
import logging
from uuid import UUID

from fastapi import HTTPException


def search_query(text):
    # Quote user words; never accept raw tsquery syntax. Limit work per request.
    words = list(dict.fromkeys(re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)))
    return ' & '.join("'" + word.replace("'", "''") + "':*" for word in words)


def read_cursor(cursor, scope):
    if not cursor:
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
        if data['scope'] != scope:
            raise ValueError()
        UUID(data['id'])
        datetime.fromisoformat(data['created_at'])
        if not math.isfinite(float(data.get('rank', 0))): raise ValueError()
        return data
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, 'Search changed or the page cursor is invalid. Start again.') from None


def next_cursor(row, scope, *, rank=False):
    data = {'scope': scope, 'id': str(row['id']), 'created_at': str(row['created_at'])}
    if rank:
        data['rank'] = float(row['rank'])
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip('=')


async def refresh_search(cur, character_id, image_id=None):
    await cur.execute("""
        UPDATE user_character_images i SET search_document =
          setweight(to_tsvector('simple', c.name || ' ' || coalesce(i.recipe->>'label','')), 'A') ||
          setweight(to_tsvector('simple', coalesce(i.recipe->>'appearance','') || ' ' || coalesce(i.recipe->>'scene','')), 'B')
        FROM user_characters c WHERE c.id=i.character_id AND c.id=%s AND (%s::uuid IS NULL OR i.id=%s)
    """, (character_id, image_id, image_id))


def save_hash(data, target):
    # source is telemetry, not content: a retry that reports a different source (or none) is the same
    # save. Leaving it out also keeps every digest identical to the ones stored before source existed.
    payload = data.model_dump(mode='json', exclude={'request_id', 'source'})
    return hashlib.sha256(json.dumps([str(target or ''), payload], sort_keys=True, separators=(',', ':')).encode()).hexdigest()


async def find_save(cur, user_id, request_id, fingerprint):
    if not request_id:
        return None
    # Same-account lock also covers retries arriving on another API instance.
    await cur.execute('SELECT id FROM users WHERE id=%s FOR UPDATE', (user_id,))
    await cur.execute("DELETE FROM character_save_requests WHERE user_id=%s AND created_at < now()-interval '24 hours'", (user_id,))
    await cur.execute('SELECT payload_hash, character_id, image_id FROM character_save_requests WHERE user_id=%s AND request_id=%s', (user_id, request_id))
    row = await cur.fetchone()
    if not row:
        return None
    if row['payload_hash'] != fingerprint:
        raise HTTPException(409, 'This save request was already used for different content. Start a new save.')
    await cur.execute('SELECT id FROM user_character_images WHERE id=%s AND character_id=%s', (row['image_id'], row['character_id']))
    if not await cur.fetchone():
        raise HTTPException(410, 'This saved look was subsequently deleted. Start a new save to create another copy.')
    return {'id': row['character_id'], 'image_id': row['image_id']}


async def record_save(cur, user_id, request_id, fingerprint, character_id, image_id, event_type, source=None):
    if request_id:
        await cur.execute('INSERT INTO character_save_requests (user_id,request_id,payload_hash,character_id,image_id) VALUES (%s,%s,%s,%s,%s)', (user_id, request_id, fingerprint, character_id, image_id))
    await record_event(cur, user_id, image_id, event_type, character_id, image_id, clean_source(event_type, source))


# ---- Usage events (character_usage_events; the source column and the client types need migration 073) ----

# Written by the server only, as part of a save or a load. They always carry the character and the look.
SERVER_EVENT_TYPES = ('character_saved', 'look_saved', 'loaded')
# Reported by the browser through POST /characters/events. The character and the look are optional.
CLIENT_EVENT_TYPES = ('picker_opened', 'save_opened', 'animate_handoff', 'unlinked')

MAX_SOURCE_LENGTH = 40
_SAVE_SOURCES = frozenset({'enlarged_result', 'enlarged_history', 'result_tile', 'history', 'characters_page', 'editor'})
# Where each kind of event may come from. Anything else is stored as NULL, never as free text.
EVENT_SOURCES = {
    'loaded': frozenset({'generator_add', 'generator_replace', 'save_dialog_add', 'save_dialog_replace',
                         'character_page', 'reference', 'region'}),
    'character_saved': _SAVE_SOURCES,
    'look_saved': _SAVE_SOURCES,
    'save_opened': _SAVE_SOURCES,
    'picker_opened': frozenset({'generator', 'region'}),
    'animate_handoff': frozenset({'character_page'}),
    'unlinked': frozenset({'undo', 'manual', 'reference', 'prompt_load', 'reset'}),
}

# One account cannot fill the table through the events route. Saves and loads are not counted or limited.
CLIENT_EVENTS_PER_HOUR = 120
CLIENT_EVENTS_PER_DAY = 1000
# Reads only this account's last day through idx_character_usage_user_date (user_id, created_at).
_RECENT_CLIENT_EVENTS_SQL = (
    "SELECT count(*) FILTER (WHERE created_at >= now()-interval '1 hour') AS last_hour, count(*) AS last_day "
    "FROM character_usage_events WHERE user_id=%s AND created_at >= now()-interval '1 day' "
    "AND event_type IN (" + ",".join(f"'{event_type}'" for event_type in CLIENT_EVENT_TYPES) + ")")


def clean_source(event_type, value):
    """The source to store for this kind of event, or None when it is missing or not on the list."""
    if not isinstance(event_type, str) or not isinstance(value, str) or len(value) > MAX_SOURCE_LENGTH:
        return None
    return value if value in EVENT_SOURCES.get(event_type, ()) else None


async def record_event(cur, user_id, event_id, event_type, character_id=None, image_id=None, source=None):
    """Store one usage event. Tracking never fails the save or load it belongs to.

    Repeats of the same (user_id, event_id) are ignored. Pass source through clean_source first.
    """
    await cur.execute('SAVEPOINT character_event')
    try:
        await cur.execute(
            "INSERT INTO character_usage_events (user_id,event_id,event_type,character_id,image_id,source) "
            "VALUES (%s::uuid,%s::uuid,%s::text,%s::uuid,%s::uuid,%s::text) ON CONFLICT DO NOTHING",
            (user_id, event_id, event_type, character_id, image_id, source))
    except Exception:
        await cur.execute('ROLLBACK TO SAVEPOINT character_event')
        logging.exception('Character usage event could not be stored with its source; is migration 073 applied?')
        # Before migration 073 there is no source column. Saves and loads were recorded without it
        # and still must be; the client event types did not exist then, so they are dropped.
        if event_type in SERVER_EVENT_TYPES and character_id and image_id:
            try:
                await cur.execute(
                    "INSERT INTO character_usage_events (user_id,event_id,event_type,character_id,image_id) "
                    "VALUES (%s::uuid,%s::uuid,%s::text,%s::uuid,%s::uuid) ON CONFLICT DO NOTHING",
                    (user_id, event_id, event_type, character_id, image_id))
            except Exception:
                await cur.execute('ROLLBACK TO SAVEPOINT character_event')
                logging.exception('Character usage event was not recorded; the save or load itself is unaffected')
    await cur.execute('RELEASE SAVEPOINT character_event')


async def record_client_event(cur, user_id, event_id, event_type, character_id=None, image_id=None, source=None):
    """Store one event reported by the browser. Returns False when it is ignored.

    Only CLIENT_EVENT_TYPES are accepted here, so a client cannot claim a save or a load. The character
    and the look are kept only when both are given and belong to this account; otherwise both are NULL.
    """
    if event_type not in CLIENT_EVENT_TYPES:
        return False
    await cur.execute(_RECENT_CLIENT_EVENTS_SQL, (user_id,))
    recent = await cur.fetchone()
    if recent and (recent['last_hour'] >= CLIENT_EVENTS_PER_HOUR or recent['last_day'] >= CLIENT_EVENTS_PER_DAY):
        return False
    character_id, image_id = await validate_attribution(cur, user_id, character_id, image_id) or (None, None)
    await record_event(cur, user_id, event_id, event_type, character_id, image_id, clean_source(event_type, source))
    return True


async def validate_attribution(cur, user_id, character_id, image_id):
    if not user_id or not character_id or not image_id:
        return None
    try:
        character_id, image_id = UUID(str(character_id)), UUID(str(image_id))
    except ValueError:
        return None
    await cur.execute('SELECT i.id FROM user_character_images i JOIN user_characters c ON c.id=i.character_id WHERE c.user_id=%s AND c.id=%s AND i.id=%s', (user_id, character_id, image_id))
    return (character_id, image_id) if await cur.fetchone() else None


async def record_attributed_job(cur, job_id, user_id, character_id, image_id, queue_type, credit_cost):
    if not user_id or not character_id or not image_id:
        return None
    await cur.execute('SAVEPOINT character_tracking')
    try:
        attribution = await validate_attribution(cur, user_id, character_id, image_id)
        if attribution:
            await cur.execute("INSERT INTO character_job_usage (job_id,user_id,character_id,image_id,queue_type,credit_cost) VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", (job_id, user_id, *attribution, queue_type, credit_cost))
    except Exception:
        await cur.execute('ROLLBACK TO SAVEPOINT character_tracking')
        logging.exception('Character job attribution failed; generation remains available')
        attribution = None
    await cur.execute('RELEASE SAVEPOINT character_tracking')
    return attribution


async def capture_character_outcomes(cur):
    await cur.execute("""
        UPDATE character_job_usage u SET status=q.status, refunded=coalesce(q.refunded,false),
          completed_at=CASE WHEN q.status IN ('completed','failed','cancelled','canceled') THEN coalesce(u.completed_at,now()) ELSE u.completed_at END
        FROM generation_queue q WHERE q.id=u.job_id
          AND (u.completed_at IS NULL OR u.refunded IS DISTINCT FROM coalesce(q.refunded,false))
    """)
    await cur.execute("DELETE FROM character_save_requests WHERE created_at < now()-interval '24 hours'")
