"""Private character galleries and reusable generation setups; no training jobs."""
from __future__ import annotations

import base64
import binascii
import io
import logging
import warnings
from uuid import UUID, uuid4

from fastapi import Depends, HTTPException, Query
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from character_queries import page as character_page
from character_support import search_query, read_cursor, next_cursor, refresh_search, save_hash, find_save, record_save, validate_attribution
from character_support import CLIENT_EVENT_TYPES, MAX_SOURCE_LENGTH, clean_source, record_event, record_client_event
from image_edit import ImageEditProvenance

MAX_UPLOAD_BYTES = 8 * 1024 * 1024


class CharacterLora(BaseModel):
    id: int | None = Field(default=None, gt=0)
    version_id: int | None = Field(default=None, gt=0)
    strength: float = Field(default=1, ge=0, le=2, allow_inf_nan=False)
    name: str = Field(default="", max_length=200)


class CharacterRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(default="Original look", min_length=1, max_length=80)
    # Empty means reuse the model currently selected in the generator.
    model: str = Field(default="", max_length=100)
    # Accommodate the complete legacy prompt (6000 + separator + 2000 scene).
    appearance: str = Field(min_length=1, max_length=8002)
    scene: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(default="", max_length=8000)
    guidance_scale: float = Field(default=4, ge=1, le=30, allow_inf_nan=False)
    width: int = Field(default=512, ge=64, le=2048)
    height: int = Field(default=512, ge=64, le=2048)
    loras: list[CharacterLora] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def bound_complete_prompt(self):
        if len(", ".join(part.strip() for part in (self.appearance, self.scene) if part.strip())) > 8002:
            raise ValueError("The complete character prompt must be at most 8002 characters")
        return self

    @field_validator("model", mode="before")
    @classmethod
    def optional_model(cls, value):
        return value.strip() if isinstance(value, str) else ("" if value is None else value)

    @field_validator("label", "appearance")
    @classmethod
    def not_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Must not be blank")
        return value


class CharacterName(BaseModel):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def not_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Choose a character name")
        return value


def _optional_source(value):
    # Usage tracking must never reject a request: a number, a list or an over-long string becomes
    # "no source" instead of a 422. The per-event allow-list (clean_source) is applied when writing.
    return value if isinstance(value, str) and len(value) <= MAX_SOURCE_LENGTH else None


def _optional_uuid(value):
    try:
        return UUID(str(value)) if value else None
    except ValueError:
        return None


class CharacterImageInput(BaseModel):
    edit_provenance: ImageEditProvenance | None = None
    request_id: UUID | None = None
    # Where the save started (tracking only). Not part of the saved look or of the retry fingerprint.
    source: str | None = None
    recipe: CharacterRecipe
    image_base64: str = Field(min_length=1, max_length=11_185_000)

    _lenient_source = field_validator("source", mode="before")(_optional_source)


class CharacterCreate(CharacterImageInput, CharacterName):
    pass


class CharacterLoadEvent(BaseModel):
    event_id: UUID
    source: str | None = None

    _lenient_source = field_validator("source", mode="before")(_optional_source)


class CharacterClientEvent(BaseModel):
    """Body of POST /characters/events. Only a missing or malformed event_id/event_type is a 422."""
    event_id: UUID
    event_type: str
    source: str | None = None
    character_id: UUID | None = None
    image_id: UUID | None = None

    _lenient_source = field_validator("source", mode="before")(_optional_source)
    _lenient_ids = field_validator("character_id", "image_id", mode="before")(_optional_uuid)


class CharacterDefaultLook(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: UUID


def normalize_character_image(encoded: str, lossless: bool = False) -> tuple[bytes, bytes]:
    """Decode, bound memory, remove metadata, and keep a compact private copy."""
    try:
        raw = base64.b64decode(encoded.split(",", 1)[-1], validate=True)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose an image smaller than 8 MB.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in {"PNG", "JPEG", "WEBP"}:
                    raise HTTPException(400, "Choose a PNG, JPEG, or WebP image.")
                if source.width * source.height > 16_000_000:
                    raise HTTPException(413, "Choose an image with at most 16 million pixels.")
                img = ImageOps.exif_transpose(source).convert("RGB")
                bound = 2048 if lossless else 1536
                img.thumbnail((bound, bound))
                output = io.BytesIO()
                img.save(output, "WEBP", quality=90, lossless=lossless)
                img.thumbnail((320, 320))
                thumb = io.BytesIO()
                img.save(thumb, "WEBP", quality=80)
                if len(output.getvalue()) > (8 if lossless else 2) * 1024 * 1024:
                    raise HTTPException(413, "Image could not be compressed. Choose a smaller image.")
                return output.getvalue(), thumb.getvalue()
    except HTTPException:
        raise
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(400, "This image could not be read. Choose a PNG, JPEG, or WebP image.") from exc


def _thumbnail(blob):
    return "data:image/webp;base64," + base64.b64encode(blob).decode("ascii") if blob else None


async def _owned(cur, character_id, user_id, *, lock=False):
    await cur.execute(
        "SELECT id, name, default_image_id, created_at, updated_at FROM user_characters WHERE id=%s AND user_id=%s"
        + (" FOR UPDATE" if lock else ""), (character_id, user_id))
    row = await cur.fetchone()
    if not row:
        raise HTTPException(404, "Character not found.")
    return row


async def _recipe(cur, recipe: CharacterRecipe, *, preparing=False, prompts_only=False):
    if prompts_only:
        return {**recipe.model_dump(), "model": "", "loras": []}
    if not preparing and len(recipe.loras) > 3:
        raise HTTPException(400, "Save up to 3 LoRAs per look. Remove extra selections before saving; the existing look is kept.")
    if not recipe.model:
        if recipe.loras:
            raise HTTPException(400, "Choose a saved model when attaching LoRAs so their compatibility can be checked.")
        return recipe.model_dump()
    await cur.execute("SELECT base_model, is_active FROM generation_models WHERE model_id=%s", (recipe.model,))
    model = await cur.fetchone()
    if not model or (preparing and not model["is_active"]):
        raise HTTPException(409, "This model is no longer available. Choose a current model in the saved setup and save again. Your image can be kept.")
    result = recipe.model_dump()
    result["loras"] = []
    seen = set()
    for lora in recipe.loras:
        if not lora.id and not lora.version_id:
            raise HTTPException(400, "A saved LoRA is missing its ID. Reselect it in the generator.")
        field, value = ("version_id", lora.version_id) if lora.version_id else ("id", lora.id)
        await cur.execute(
            f"SELECT id, version_id, name, version, base_model, file_path, is_active FROM lora_metadata WHERE {field}=%s",
            (value,))
        row = await cur.fetchone()
        if not row or row["base_model"] != model["base_model"] or (preparing and (not row["is_active"] or not row["file_path"])):
            raise HTTPException(409, "A saved LoRA is unavailable or incompatible with this model. Save a new look with compatible LoRAs.")
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        item = {key: row[key] for key in ("id", "version_id", "name")}
        item["strength"] = lora.strength
        if preparing:
            item.update({key: row[key] for key in ("version", "base_model", "file_path")})
        result["loras"].append(item)
    return result


def register_character_routes(app, *, pool_getter, require_auth_dep):
    class PrivateResponses:
        def __init__(self, app): self.app = app
        async def __call__(self, scope, receive, send):
            async def private_send(message):
                if message['type'] == 'http.response.start' and (scope.get('path') == '/characters' or scope.get('path', '').startswith('/characters/')):
                    message['headers'] = [(k,v) for k,v in message.get('headers', []) if k.lower() != b'cache-control'] + [(b'cache-control', b'private, no-store')]
                await send(message)
            await self.app(scope, receive, private_send)
    app.add_middleware(PrivateResponses)

    @app.get('/characters/search')
    async def search_characters(q: str = Query('', max_length=300), cursor: str | None = Query(None, max_length=2000), page_size: int = Query(40, ge=1, le=100), character_id: UUID | None = None, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                return await character_page(cur, user['user_id'], page_size, q, cursor, character_id)

    @app.get('/characters/{character_id}/images')
    async def list_looks(character_id: UUID, q: str = Query('', max_length=300), cursor: str | None = Query(None, max_length=2000), page_size: int = Query(40, ge=1, le=100), user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user['user_id'])
                return await character_page(cur, user['user_id'], page_size, q, cursor, character_id)

    @app.post('/characters/{character_id}/images/{image_id}/used', status_code=204)
    async def record_load(character_id: UUID, image_id: UUID, data: CharacterLoadEvent, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                if not await validate_attribution(cur, user['user_id'], character_id, image_id):
                    raise HTTPException(404, 'Saved look not found.')
                await record_event(cur, user['user_id'], data.event_id, 'loaded', character_id, image_id, clean_source('loaded', data.source))
        return Response(status_code=204)

    # Registered before /characters/{character_id} so that "events" is never read as a character id.
    @app.post('/characters/events', status_code=204)
    async def record_usage_event(data: CharacterClientEvent, user=Depends(require_auth_dep)):
        # Best-effort tracking from the browser (picker opened, save opened, animate handoff, unlinked).
        # A signed-in caller always gets 204: unknown types, the per-account cap and database errors
        # all mean "not recorded", never an error the page would have to handle. Saves and loads are
        # not client event types, so they cannot be claimed here.
        if data.event_type in CLIENT_EVENT_TYPES:
            try:
                async with pool_getter().connection() as conn:
                    async with conn.cursor(row_factory=dict_row) as cur:
                        await record_client_event(cur, user['user_id'], data.event_id, data.event_type, data.character_id, data.image_id, data.source)
            except Exception:
                logging.exception('Character usage event was not recorded')
        return Response(status_code=204)

    @app.get("/characters")
    async def list_characters(response: Response, page_size: int | None = Query(None, ge=1, le=100), q: str = Query("", max_length=300), cursor: str | None = Query(None, max_length=2000), user=Depends(require_auth_dep)):
        response.headers["Cache-Control"] = "private, no-store"
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                if page_size is not None:
                    result = await character_page(cur, user['user_id'], page_size, q, cursor, characters=True)
                    return {'characters': result['items'], 'next_cursor': result['next_cursor'], 'limits': {'characters': None, 'images_per_character': None}}
                await cur.execute("""
                    SELECT c.id, c.name, c.updated_at, cover.id AS default_image_id,
                      (SELECT count(*) FROM user_character_images i WHERE i.character_id=c.id) AS image_count,
                      cover.thumbnail_blob AS thumbnail
                    FROM user_characters c
                    LEFT JOIN LATERAL (
                      SELECT i.id, i.thumbnail_blob FROM user_character_images i WHERE i.character_id=c.id
                      ORDER BY CASE WHEN i.id=c.default_image_id THEN 0 ELSE 1 END, i.created_at, i.id LIMIT 1
                    ) cover ON true
                    WHERE c.user_id=%s ORDER BY c.updated_at DESC, c.id
                """, (user["user_id"],))
                rows = await cur.fetchall()
        return {"characters": [{**r, "thumbnail": _thumbnail(r["thumbnail"])} for r in rows],
                "limits": {"characters": None, "images_per_character": None}}

    @app.get("/characters/{character_id}")
    async def get_character(character_id: UUID, response: Response, page_size: int | None = Query(None, ge=1, le=100), image_id: UUID | None = None, user=Depends(require_auth_dep)):
        response.headers["Cache-Control"] = "private, no-store"
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                character = await _owned(cur, character_id, user["user_id"])
                if page_size is not None:
                    result = await character_page(cur, user['user_id'], page_size, character_id=character_id)
                    await cur.execute("SELECT id,recipe,thumbnail_blob,created_at,edit_provenance FROM user_character_images WHERE character_id=%s ORDER BY CASE WHEN id=%s THEN 0 ELSE 1 END,created_at,id LIMIT 1", (character_id, character['default_image_id']))
                    default = await cur.fetchone()
                    await cur.execute("SELECT count(*) AS total FROM user_character_images WHERE character_id=%s", (character_id,))
                    total = (await cur.fetchone())['total']
                    extras = [default] if default else []
                    if image_id:
                        await cur.execute("SELECT id,recipe,thumbnail_blob,created_at,edit_provenance FROM user_character_images WHERE character_id=%s AND id=%s", (character_id, image_id))
                        selected = await cur.fetchone()
                        if not selected:
                            raise HTTPException(404, 'This saved look is no longer available. Choose another look.')
                        extras.append(selected)
                    images = result['items']
                    for extra in extras:
                        if not any(str(i['id']) == str(extra['id']) for i in images):
                            images.append({**{k:v for k,v in extra.items() if k != 'thumbnail_blob'}, 'thumbnail': _thumbnail(extra['thumbnail_blob'])})
                    return {**character, 'default_image_id': default['id'] if default else None, 'image_count': total, 'images': images, 'next_cursor': result['next_cursor']}
                await cur.execute("""
                    SELECT id, recipe, thumbnail_blob, created_at, edit_provenance FROM user_character_images WHERE character_id=%s
                    ORDER BY CASE WHEN id=%s THEN 0 ELSE 1 END, created_at, id
                """, (character_id, character.get("default_image_id")))
                rows = await cur.fetchall()
        return {**character, "default_image_id": rows[0]["id"] if rows else None,
                "images": [{"id": r["id"], "recipe": r["recipe"], "thumbnail": _thumbnail(r["thumbnail_blob"]), "created_at": r["created_at"], "edit_provenance": r.get("edit_provenance")} for r in rows]}

    @app.post("/characters", status_code=201)
    async def create_character(data: CharacterCreate, user=Depends(require_auth_dep)):
        # Image processing occurs before holding database locks.
        from starlette.concurrency import run_in_threadpool
        blob, thumb = await run_in_threadpool(normalize_character_image, data.image_base64, bool(data.edit_provenance))
        character_id, image_id = uuid4(), uuid4()
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                previous = await find_save(cur, user["user_id"], data.request_id, save_hash(data, None))
                if previous:
                    return previous
                recipe = await _recipe(cur, data.recipe)
                await cur.execute("INSERT INTO user_characters (id,user_id,name) VALUES (%s,%s,%s)", (character_id, user["user_id"], data.name))
                await cur.execute("INSERT INTO user_character_images (id,character_id,recipe,image_blob,thumbnail_blob,edit_provenance) VALUES (%s,%s,%s,%s,%s,%s)", (image_id, character_id, Jsonb(recipe), blob, thumb, Jsonb(data.edit_provenance.model_dump()) if data.edit_provenance else None))
                await cur.execute("UPDATE user_characters SET default_image_id=%s WHERE id=%s", (image_id, character_id))
                await refresh_search(cur, character_id, image_id)
                await record_save(cur, user["user_id"], data.request_id, save_hash(data, None), character_id, image_id, 'character_saved', data.source)
        return {"id": character_id, "image_id": image_id}

    @app.patch("/characters/{character_id}/default-look")
    async def set_default_look(character_id: UUID, data: CharacterDefaultLook, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                # Use the same parent lock as add/remove, so a chosen image cannot
                # disappear between ownership validation and setting the default.
                await _owned(cur, character_id, user["user_id"], lock=True)
                await cur.execute("SELECT id FROM user_character_images WHERE id=%s AND character_id=%s", (data.image_id, character_id))
                if not await cur.fetchone():
                    raise HTTPException(404, "Saved image not found.")
                await cur.execute("UPDATE user_characters SET default_image_id=%s,updated_at=NOW() WHERE id=%s", (data.image_id, character_id))
        return {"id": character_id, "default_image_id": data.image_id}

    @app.patch("/characters/{character_id}")
    async def rename_character(character_id: UUID, data: CharacterName, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user["user_id"], lock=True)
                await cur.execute("UPDATE user_characters SET name=%s,updated_at=NOW() WHERE id=%s", (data.name, character_id))
                await refresh_search(cur, character_id)
        return {"id": character_id, "name": data.name}

    @app.delete("/characters/{character_id}", status_code=204)
    async def delete_character(character_id: UUID, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user["user_id"], lock=True)
                await cur.execute("DELETE FROM user_characters WHERE id=%s", (character_id,))
        return Response(status_code=204)

    @app.post("/characters/{character_id}/images", status_code=201)
    async def add_image(character_id: UUID, data: CharacterImageInput, user=Depends(require_auth_dep)):
        from starlette.concurrency import run_in_threadpool
        blob, thumb = await run_in_threadpool(normalize_character_image, data.image_base64, bool(data.edit_provenance))
        image_id = uuid4()
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                previous = await find_save(cur, user["user_id"], data.request_id, save_hash(data, character_id))
                if previous:
                    return previous
                await _owned(cur, character_id, user["user_id"], lock=True)
                recipe = await _recipe(cur, data.recipe)
                await cur.execute("INSERT INTO user_character_images (id,character_id,recipe,image_blob,thumbnail_blob,edit_provenance) VALUES (%s,%s,%s,%s,%s,%s)", (image_id, character_id, Jsonb(recipe), blob, thumb, Jsonb(data.edit_provenance.model_dump()) if data.edit_provenance else None))
                await cur.execute("UPDATE user_characters SET updated_at=NOW() WHERE id=%s", (character_id,))
                await refresh_search(cur, character_id, image_id)
                await record_save(cur, user["user_id"], data.request_id, save_hash(data, character_id), character_id, image_id, 'look_saved', data.source)
        return {"id": character_id, "image_id": image_id}

    @app.patch("/characters/{character_id}/images/{image_id}")
    async def update_recipe(character_id: UUID, image_id: UUID, data: CharacterRecipe, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user["user_id"], lock=True)
                recipe = await _recipe(cur, data)
                await cur.execute("UPDATE user_character_images SET recipe=%s WHERE id=%s AND character_id=%s RETURNING id", (Jsonb(recipe), image_id, character_id))
                if not await cur.fetchone():
                    raise HTTPException(404, "Saved image not found.")
                await cur.execute("UPDATE user_characters SET updated_at=NOW() WHERE id=%s", (character_id,))
                await refresh_search(cur, character_id, image_id)
        return {"recipe": recipe}

    @app.get("/characters/{character_id}/images/{image_id}/prepare")
    async def prepare_recipe(character_id: UUID, image_id: UUID, response: Response, prompts_only: bool = False, user=Depends(require_auth_dep)):
        response.headers["Cache-Control"] = "private, no-store"
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user["user_id"])
                await cur.execute("SELECT recipe FROM user_character_images WHERE id=%s AND character_id=%s", (image_id, character_id))
                row = await cur.fetchone()
                if not row:
                    raise HTTPException(404, "Saved image not found.")
                return {"recipe": await _recipe(cur, CharacterRecipe(**row["recipe"]), preparing=True, prompts_only=prompts_only)}

    @app.get("/characters/{character_id}/images/{image_id}/media")
    async def get_media(character_id: UUID, image_id: UUID, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user["user_id"])
                await cur.execute("SELECT image_blob FROM user_character_images WHERE id=%s AND character_id=%s", (image_id, character_id))
                row = await cur.fetchone()
                if not row:
                    raise HTTPException(404, "Saved image not found.")
        return Response(bytes(row["image_blob"]), media_type="image/webp", headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    @app.delete("/characters/{character_id}/images/{image_id}", status_code=204)
    async def delete_image(character_id: UUID, image_id: UUID, user=Depends(require_auth_dep)):
        async with pool_getter().connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await _owned(cur, character_id, user["user_id"], lock=True)
                await cur.execute("SELECT count(*) AS total FROM user_character_images WHERE character_id=%s", (character_id,))
                if (await cur.fetchone())["total"] <= 1:
                    raise HTTPException(409, "Keep at least one image, or delete the character instead.")
                await cur.execute("DELETE FROM user_character_images WHERE id=%s AND character_id=%s RETURNING id", (image_id, character_id))
                if not await cur.fetchone():
                    raise HTTPException(404, "Saved image not found.")
                # The FK clears a deleted default. Persist the same oldest-look
                # fallback used for legacy characters, without changing a surviving default.
                await cur.execute("""
                    UPDATE user_characters SET default_image_id=COALESCE(default_image_id,
                      (SELECT id FROM user_character_images WHERE character_id=%s ORDER BY created_at, id LIMIT 1)),
                      updated_at=NOW() WHERE id=%s
                """, (character_id, character_id))
        return Response(status_code=204)
