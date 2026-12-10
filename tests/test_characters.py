"""API contract tests through ASGI, with scoped SQL responses and no external services."""
import base64
import io
import json
import re
import unittest
from pathlib import Path
from uuid import UUID
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException
from PIL import Image
from pydantic import ValidationError

import character_support
from character_support import clean_source, save_hash
from characters import CharacterCreate, CharacterImageInput, CharacterRecipe, normalize_character_image, register_character_routes

USER = "11111111-1111-4111-8111-111111111111"
CHARACTER = "22222222-2222-4222-8222-222222222222"
IMAGE = "33333333-3333-4333-8333-333333333333"
EVENT = "55555555-5555-4555-8555-555555555555"
RECIPE = {"label": "Everyday", "model": "illustrious", "appearance": "blue fox, green eyes", "scene": "standing in a forest", "loras": []}
PLAIN_RECIPE = {key: value for key, value in RECIPE.items() if key != "model"}  # prompts only: no model lookup

# The agreed sources per event type, written out here so a change to the server list fails a test.
SAVE_SOURCES = {"enlarged_result", "enlarged_history", "result_tile", "history", "characters_page", "editor"}
SOURCES = {
    "loaded": {"generator_add", "generator_replace", "save_dialog_add", "save_dialog_replace", "character_page", "reference", "region"},
    "character_saved": SAVE_SOURCES, "look_saved": SAVE_SOURCES, "save_opened": SAVE_SOURCES,
    "picker_opened": {"generator", "region"},
    "animate_handoff": {"character_page"},
    "unlinked": {"undo", "manual", "reference", "prompt_load", "reset"},
}
CLIENT_TYPES = ("picker_opened", "save_opened", "animate_handoff", "unlinked")
SERVER_TYPES = ("character_saved", "look_saved", "loaded")
# Values a broken or newer client might send: none may cause a 422, all are stored as NULL.
GARBAGE_SOURCES = (7, 1.5, True, ["history"], {"source": "history"}, "x" * 500, "", "made_up_word", "History", " history")
NO_RECENT_EVENTS = {"last_hour": 0, "last_day": 0}


def image_base64(color="blue"):
    stream = io.BytesIO()
    Image.new("RGB", (64, 96), color).save(stream, "PNG")
    return base64.b64encode(stream.getvalue()).decode()


class FakeCursor:
    def __init__(self, rows):
        self.rows = list(rows)
        self.queries = []

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    async def execute(self, sql, params=None): self.queries.append((sql, params))
    async def fetchone(self): return self.rows.pop(0)
    async def fetchall(self): return self.rows.pop(0)


class PreMigrationCursor(FakeCursor):
    """The database before migration 073: character_usage_events has no source column.

    As in PostgreSQL, a failed statement leaves the transaction unusable until the savepoint is restored.
    reject_all_events also refuses the original INSERT (for example a missing or locked table).
    """
    def __init__(self, rows, *, reject_all_events=False):
        super().__init__(rows)
        self.aborted = False
        self.reject_all_events = reject_all_events

    async def execute(self, sql, params=None):
        await super().execute(sql, params)
        if sql.startswith("ROLLBACK TO SAVEPOINT"):
            self.aborted = False
        elif self.aborted:
            raise RuntimeError("current transaction is aborted, commands ignored until end of transaction block")
        elif "INSERT INTO character_usage_events" in sql and (self.reject_all_events or "source" in sql):
            self.aborted = True
            raise RuntimeError('column "source" of relation "character_usage_events" does not exist')


class FakePool:
    def __init__(self, rows):
        self.cur = FakeCursor(rows)
        self.failed = False

    def connection(self): return self
    def cursor(self, **kwargs): return self.cur
    async def __aenter__(self): return self
    async def __aexit__(self, exc_type, *args):
        self.failed = bool(exc_type)
        return False


async def request(app, method, path, data=None, authenticated=True):
    """Exercise FastAPI routing, dependencies, validation, and response encoding."""
    body = json.dumps(data).encode() if data is not None else b""
    headers = [(b"content-type", b"application/json")]
    if authenticated: headers.append((b"authorization", b"Bearer test-user"))
    parsed = urlsplit(path)
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": parsed.path, "raw_path": parsed.path.encode(), "query_string": parsed.query.encode(),
             "root_path": "", "headers": headers, "server": ("test", 80), "client": ("127.0.0.1", 1000)}
    messages = []
    async def receive(): return {"type": "http.request", "body": body, "more_body": False}
    async def send(message): messages.append(message)
    await app(scope, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), payload


class CharacterRouteCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = FakePool([])
        self.app = FastAPI()
        async def auth(authorization: str | None = Header(default=None)):
            if authorization != "Bearer test-user": raise HTTPException(401, "Authentication required")
            return {"user_id": USER}
        register_character_routes(self.app, pool_getter=lambda: self.pool, require_auth_dep=auth)

    def rows(self, *rows): self.pool.cur.rows = list(rows)


class CharacterApiTests(CharacterRouteCase):
    async def test_every_endpoint_requires_authentication(self):
        data = {"name": "Ash", "recipe": RECIPE, "image_base64": image_base64()}
        for method, path, payload in [
            ("GET", "/characters", None), ("POST", "/characters", data),
            ("GET", f"/characters/{CHARACTER}", None), ("PATCH", f"/characters/{CHARACTER}", {"name": "Ash"}),
            ("PATCH", f"/characters/{CHARACTER}/default-look", {"image_id": IMAGE}),
            ("DELETE", f"/characters/{CHARACTER}", None), ("POST", f"/characters/{CHARACTER}/images", data),
            ("GET", f"/characters/{CHARACTER}/images/{IMAGE}/media", None),
            ("GET", f"/characters/{CHARACTER}/images/{IMAGE}/prepare", None),
            ("PATCH", f"/characters/{CHARACTER}/images/{IMAGE}", RECIPE),
            ("DELETE", f"/characters/{CHARACTER}/images/{IMAGE}", None),
            ("POST", f"/characters/{CHARACTER}/images/{IMAGE}/used", {"event_id": EVENT, "source": "generator_add"}),
            ("POST", "/characters/events", {"event_id": EVENT, "event_type": "picker_opened", "source": "generator"}),
        ]:
            with self.subTest(path=path, method=method):
                status, _, _ = await request(self.app, method, path, payload, False)
                self.assertEqual(status, 401)
        self.assertEqual(self.pool.cur.queries, [])

    async def test_foreign_character_is_hidden_for_all_item_actions(self):
        for method, suffix, payload in [
            ("GET", "", None), ("PATCH", "", {"name": "Other"}), ("DELETE", "", None),
            ("PATCH", "/default-look", {"image_id": IMAGE}),
            ("POST", "/images", {"recipe": RECIPE, "image_base64": image_base64()}),
            ("GET", f"/images/{IMAGE}/media", None), ("GET", f"/images/{IMAGE}/prepare", None),
            ("PATCH", f"/images/{IMAGE}", RECIPE), ("DELETE", f"/images/{IMAGE}", None),
        ]:
            self.rows(None)
            self.pool.cur.queries.clear()
            with self.subTest(method=method, suffix=suffix):
                status, _, _ = await request(self.app, method, f"/characters/{CHARACTER}{suffix}", payload)
                self.assertEqual(status, 404)
                self.assertEqual(len(self.pool.cur.queries), 1)
                sql, params = self.pool.cur.queries[0]
                self.assertIn("user_id=%s", sql)
                self.assertEqual(params, (UUID(CHARACTER), USER))

    async def test_create_normalizes_media_and_scopes_parent_to_owner(self):
        self.rows({"base_model": "Illustrious", "is_active": True})
        status, _, body = await request(self.app, "POST", "/characters", {"name": "  Ash  ", "recipe": RECIPE, "image_base64": image_base64()})
        self.assertEqual(status, 201)
        result = json.loads(body)
        parent = next(params for sql, params in self.pool.cur.queries if "INSERT INTO user_characters " in sql)
        self.assertEqual(parent, (UUID(result["id"]), USER, "Ash"))
        saved = next(params for sql, params in self.pool.cur.queries if "INSERT INTO user_character_images " in sql)
        self.assertEqual(saved[1], parent[0])
        self.assertEqual(Image.open(io.BytesIO(saved[3])).format, "WEBP")
        self.assertEqual(saved[2].obj["appearance"], RECIPE["appearance"])
        initial_default = next(params for sql, params in self.pool.cur.queries if "SET default_image_id=" in sql)
        self.assertEqual(initial_default, (UUID(result["image_id"]), UUID(result["id"])))

    async def test_default_look_is_owned_and_updated_under_parent_lock(self):
        self.rows({"id": CHARACTER}, {"id": IMAGE})
        status, _, body = await request(self.app, "PATCH", f"/characters/{CHARACTER}/default-look", {"image_id": IMAGE})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"id": CHARACTER, "default_image_id": IMAGE})
        self.assertIn("FOR UPDATE", self.pool.cur.queries[0][0])
        self.assertIn("id=%s AND character_id=%s", self.pool.cur.queries[1][0])
        self.assertEqual(self.pool.cur.queries[1][1], (UUID(IMAGE), UUID(CHARACTER)))
        self.assertEqual(self.pool.cur.queries[2][1], (UUID(IMAGE), UUID(CHARACTER)))

    async def test_default_look_rejects_missing_or_foreign_image_without_mutation(self):
        self.rows({"id": CHARACTER}, None)
        status, _, _ = await request(self.app, "PATCH", f"/characters/{CHARACTER}/default-look", {"image_id": IMAGE})
        self.assertEqual(status, 404)
        self.assertEqual(len(self.pool.cur.queries), 2)
        self.assertTrue(self.pool.failed)

    async def test_invalid_default_look_is_rejected_before_database_access(self):
        for payload in ({}, {"image_id": "not-an-id"}, {"image_id": IMAGE, "user_id": USER}):
            status, _, _ = await request(self.app, "PATCH", f"/characters/{CHARACTER}/default-look", payload)
            self.assertEqual(status, 422)
        self.assertEqual(self.pool.cur.queries, [])

    async def test_saving_does_not_check_character_count(self):
        self.rows({"base_model": "Illustrious", "is_active": True})
        status, _, _ = await request(self.app, "POST", "/characters", {"name": "Ash", "recipe": RECIPE, "image_base64": image_base64()})
        self.assertEqual(status, 201)
        self.assertFalse(any('count(*)' in sql for sql, _ in self.pool.cur.queries))

    async def test_prompt_only_save_and_prepare_do_not_query_models(self):
        plain = {key: value for key, value in RECIPE.items() if key != "model"}
        self.rows()
        status, _, _ = await request(self.app, "POST", "/characters", {"name": "Ash", "recipe": plain, "image_base64": image_base64()})
        self.assertEqual(status, 201)
        self.assertFalse(any("generation_models" in sql for sql, _ in self.pool.cur.queries))
        self.rows({"id": CHARACTER}, {"recipe": plain})
        status, _, body = await request(self.app, "GET", f"/characters/{CHARACTER}/images/{IMAGE}/prepare")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["recipe"]["model"], "")

    async def test_loras_without_model_require_a_compatible_saved_model(self):
        self.rows()
        status, _, _ = await request(self.app, "POST", "/characters", {"name": "Ash", "recipe": {**RECIPE, "model": None, "loras": [{"id": 7}]}, "image_base64": image_base64()})
        self.assertEqual(status, 400)
        self.assertTrue(self.pool.failed)

    async def test_saving_more_looks_keeps_parent_lock_without_count_limit(self):
        self.rows({"id": CHARACTER}, {"base_model": "Illustrious", "is_active": True})
        status, _, _ = await request(self.app, "POST", f"/characters/{CHARACTER}/images", {"recipe": RECIPE, "image_base64": image_base64()})
        self.assertEqual(status, 201)
        self.assertIn('FOR UPDATE', self.pool.cur.queries[0][0])
        self.assertFalse(any('count(*)' in sql for sql, _ in self.pool.cur.queries))

    async def test_incompatible_lora_cannot_be_saved(self):
        self.rows({"base_model": "Illustrious", "is_active": True}, {"id": 7, "base_model": "Anima"})
        recipe = {**RECIPE, "loras": [{"id": 7, "strength": .8, "file_path": "untrusted"}]}
        status, _, _ = await request(self.app, "POST", "/characters", {"name": "Ash", "recipe": recipe, "image_base64": image_base64()})
        self.assertEqual(status, 409)
        self.assertTrue(self.pool.failed)
        self.assertFalse(any("INSERT" in sql for sql, _ in self.pool.cur.queries))

    async def test_prepare_blocks_retired_model_without_replacing_it(self):
        self.rows({"id": CHARACTER}, {"recipe": RECIPE}, {"base_model": "Illustrious", "is_active": False})
        status, _, _ = await request(self.app, "GET", f"/characters/{CHARACTER}/images/{IMAGE}/prepare")
        self.assertEqual(status, 409)

    async def test_prepare_hydrates_loras_from_server_not_client_paths(self):
        recipe = {**RECIPE, "loras": [{"id": 7, "strength": .65, "name": "forged", "file_path": "untrusted"}]}
        self.rows({"id": CHARACTER}, {"recipe": recipe}, {"base_model": "Illustrious", "is_active": True},
                  {"id": 7, "version_id": 19, "name": "Fox", "version": "v2", "base_model": "Illustrious", "file_path": "trusted.safetensors", "is_active": True})
        status, _, body = await request(self.app, "GET", f"/characters/{CHARACTER}/images/{IMAGE}/prepare")
        self.assertEqual(status, 200)
        lora = json.loads(body)["recipe"]["loras"][0]
        self.assertEqual(lora["file_path"], "trusted.safetensors")
        self.assertEqual(lora["strength"], .65)

    async def test_media_is_private_and_checks_image_parent(self):
        self.rows({"id": CHARACTER}, {"image_blob": b"image-bytes"})
        status, headers, body = await request(self.app, "GET", f"/characters/{CHARACTER}/images/{IMAGE}/media")
        self.assertEqual(status, 200)
        self.assertEqual(headers[b"cache-control"], b"private, no-store")
        self.assertEqual(body, b"image-bytes")
        self.assertEqual(self.pool.cur.queries[-1][1], (UUID(IMAGE), UUID(CHARACTER)))

    async def test_last_image_cannot_be_removed(self):
        self.rows({"id": CHARACTER}, {"total": 1})
        status, _, _ = await request(self.app, "DELETE", f"/characters/{CHARACTER}/images/{IMAGE}")
        self.assertEqual(status, 409)

    async def test_invalid_inputs_rejected_before_database_access(self):
        for payload in [{"name": " ", "recipe": RECIPE, "image_base64": image_base64()},
                        {"name": "Ash", "recipe": {**RECIPE, "appearance": " "}, "image_base64": image_base64()},
                        {"name": "Ash", "recipe": RECIPE, "image_base64": "invalid image"}]:
            status, _, _ = await request(self.app, "POST", "/characters", payload)
            self.assertIn(status, (400, 422))
        self.assertEqual(self.pool.cur.queries, [])

    async def test_complete_legacy_prompt_can_be_saved_and_prepared_without_truncation(self):
        merged = "a" * 6000 + ", " + "s" * 2000
        recipe = {**RECIPE, "model": "", "appearance": merged, "scene": ""}
        self.rows({"id": CHARACTER}, {"id": IMAGE})
        status, _, body = await request(self.app, "PATCH", f"/characters/{CHARACTER}/images/{IMAGE}", recipe)
        self.assertEqual(status, 200)
        stored = json.loads(body)["recipe"]
        self.assertEqual(stored["appearance"], merged)
        self.assertEqual(stored["scene"], "")
        self.rows({"id": CHARACTER}, {"recipe": stored})
        status, _, body = await request(self.app, "GET", f"/characters/{CHARACTER}/images/{IMAGE}/prepare")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["recipe"]["appearance"], merged)


class CharacterUsageTrackingTests(CharacterRouteCase):
    """Usage events: sources, the browser events route, and a database without migration 073."""
    USED = f"/characters/{CHARACTER}/images/{IMAGE}/used"
    TRACKED = ["SAVEPOINT character_event", "INSERT", "RELEASE SAVEPOINT character_event"]
    TRACKED_WITHOUT_SOURCE = ["SAVEPOINT character_event", "INSERT", "ROLLBACK TO SAVEPOINT character_event", "INSERT", "RELEASE SAVEPOINT character_event"]

    def statements(self):
        return [sql for sql, _ in self.pool.cur.queries]

    def event_inserts(self):
        return [(sql, params) for sql, params in self.pool.cur.queries if "INSERT INTO character_usage_events" in sql]

    def stored_events(self):
        """Rows written with their source: (account, event id, type, character, look, source)."""
        return [params for sql, params in self.event_inserts() if "source" in sql]

    def tracking_steps(self):
        """What the tracking code did after opening its savepoint, with INSERT statements shortened."""
        statements = self.statements()
        steps = statements[statements.index("SAVEPOINT character_event"):]
        return ["INSERT" if step.startswith("INSERT INTO character_usage_events") else step for step in steps]

    async def post_event(self, **body):
        status, _, _ = await request(self.app, "POST", "/characters/events", {"event_id": EVENT, **body})
        return status

    def source_cases(self, event_type, *wrong_for_this_type):
        """(extra request fields, source expected in the database) for old clients, valid and invalid values."""
        return ([({}, None)] + [({"source": source}, source) for source in sorted(SOURCES[event_type])]
                + [({"source": value}, None) for value in GARBAGE_SOURCES + wrong_for_this_type + (None,)])

    # ---- sources ----

    def test_source_allow_list_is_per_event_type(self):
        every_source = set().union(*SOURCES.values())
        for event_type, allowed in SOURCES.items():
            for source in every_source:
                with self.subTest(event_type=event_type, source=source):
                    self.assertEqual(clean_source(event_type, source), source if source in allowed else None)
            for value in GARBAGE_SOURCES + (None,):
                with self.subTest(event_type=event_type, value=value):
                    self.assertIsNone(clean_source(event_type, value))
        for event_type in ("made_up", "", None, ["loaded"]):
            self.assertIsNone(clean_source(event_type, "history"))
        self.assertEqual(set(character_support.EVENT_SOURCES), set(SOURCES))

    def test_save_fingerprint_ignores_source_and_is_unchanged_from_before_sources(self):
        # Digests produced by save_hash before `source` existed (computed from the untouched function,
        # 2026-11-18). character_save_requests keeps them for 24 hours, so a retry that straddles the
        # deploy, or that reports another source, must produce exactly the same digest.
        create = {"name": "Ash", "recipe": RECIPE, "image_base64": "aW1hZ2U="}
        look = {"recipe": {**RECIPE, "loras": [{"id": 7, "strength": 0.65}]}, "image_base64": "aW1hZ2U="}
        created = "bf85bd293b927422dd4768c0f7d31a3185d61762557926a2bf6a6f21e5f4cf31"
        added = "eb78ca42f39c88b47c2de451128ebf013c7195d9deb0b00ccf9646337d444170"
        for extra in ({}, {"source": "history"}, {"source": "editor"}, {"source": 7}, {"source": "x" * 500},
                      {"request_id": EVENT}, {"request_id": EVENT, "source": "enlarged_result"}):
            with self.subTest(extra=extra):
                self.assertEqual(save_hash(CharacterCreate(**create, **extra), None), created)
                self.assertEqual(save_hash(CharacterImageInput(**look, **extra), UUID(CHARACTER)), added)
        self.assertNotEqual(save_hash(CharacterCreate(**{**create, "name": "Other"}), None), created)
        self.assertNotEqual(save_hash(CharacterImageInput(**look), UUID(IMAGE)), added)

    async def test_load_stores_an_allowed_source_and_null_for_anything_else(self):
        for extra, stored in self.source_cases("loaded", "history", "generator"):
            self.rows({"id": IMAGE})
            self.pool.cur.queries.clear()
            with self.subTest(extra=extra):
                status, _, _ = await request(self.app, "POST", self.USED, {"event_id": EVENT, **extra})
                self.assertEqual(status, 204)
                self.assertEqual(self.stored_events(), [(USER, UUID(EVENT), "loaded", UUID(CHARACTER), UUID(IMAGE), stored)])
                self.assertEqual(self.tracking_steps(), self.TRACKED)
                self.assertIn("ON CONFLICT DO NOTHING", self.event_inserts()[0][0])

    async def test_load_of_a_look_the_caller_does_not_own_is_404_and_records_nothing(self):
        self.rows(None)
        status, _, _ = await request(self.app, "POST", self.USED, {"event_id": EVENT, "source": "generator_add"})
        self.assertEqual(status, 404)
        self.assertEqual(self.pool.cur.queries[0][1], (USER, UUID(CHARACTER), UUID(IMAGE)))
        self.assertEqual(len(self.pool.cur.queries), 1)

    async def test_saves_store_an_allowed_source_and_null_for_anything_else(self):
        image = image_base64()
        for path, event_type in (("/characters", "character_saved"), (f"/characters/{CHARACTER}/images", "look_saved")):
            for extra, stored in self.source_cases(event_type, "generator_add", "region"):
                self.rows(*([{"id": CHARACTER}] if event_type == "look_saved" else []))
                self.pool.cur.queries.clear()
                with self.subTest(event_type=event_type, extra=extra):
                    status, _, body = await request(self.app, "POST", path, {"name": "Ash", "recipe": PLAIN_RECIPE, "image_base64": image, **extra})
                    self.assertEqual(status, 201)
                    ids = json.loads(body)
                    self.assertEqual(self.stored_events(), [(USER, UUID(ids["image_id"]), event_type, UUID(ids["id"]), UUID(ids["image_id"]), stored)])
                    self.assertEqual(self.tracking_steps(), self.TRACKED)
                    saved = next(params for sql, params in self.pool.cur.queries if "INSERT INTO user_character_images " in sql)
                    self.assertNotIn("source", saved[2].obj)

    async def test_retry_with_a_different_or_missing_source_returns_the_original_ids(self):
        for path, rows_before_saving in (("/characters", [None]), (f"/characters/{CHARACTER}/images", [None, {"id": CHARACTER}])):
            payload = {"name": "Ash", "recipe": PLAIN_RECIPE, "image_base64": image_base64(), "request_id": EVENT, "source": "history"}
            self.rows(*rows_before_saving)  # first: no earlier save with this request id
            self.pool.cur.queries.clear()
            status, _, body = await request(self.app, "POST", path, payload)
            self.assertEqual(status, 201)
            first = json.loads(body)
            remembered = next(params for sql, params in self.pool.cur.queries if "INSERT INTO character_save_requests" in sql)
            self.assertEqual((remembered[0], remembered[1], remembered[3], remembered[4]), (USER, UUID(EVENT), UUID(first["id"]), UUID(first["image_id"])))
            earlier = {"payload_hash": remembered[2], "character_id": first["id"], "image_id": first["image_id"]}
            without_source = {key: value for key, value in payload.items() if key != "source"}
            for retry in ({**payload, "source": "editor"}, without_source, {**payload, "source": 7}, {**payload, "source": "x" * 500}):
                self.rows(earlier, {"id": first["image_id"]})
                self.pool.cur.queries.clear()
                with self.subTest(path=path, source=retry.get("source", "(missing)")):
                    status, _, body = await request(self.app, "POST", path, retry)
                    self.assertEqual(status, 201)
                    self.assertEqual(json.loads(body), first)
                    self.assertFalse(any("INSERT" in sql for sql in self.statements()))
            # The fingerprint still guards the content itself.
            self.rows(earlier)
            status, _, _ = await request(self.app, "POST", path, {**payload, "recipe": {**PLAIN_RECIPE, "appearance": "red fox"}})
            self.assertEqual(status, 409)

    # ---- POST /characters/events ----

    async def test_client_event_stores_an_allowed_source_and_null_for_anything_else(self):
        for event_type in CLIENT_TYPES:
            for extra, stored in self.source_cases(event_type, "generator_add", "save_dialog_replace"):
                self.rows(NO_RECENT_EVENTS)
                self.pool.cur.queries.clear()
                with self.subTest(event_type=event_type, extra=extra):
                    self.assertEqual(await self.post_event(event_type=event_type, **extra), 204)
                    self.assertEqual(self.stored_events(), [(USER, UUID(EVENT), event_type, None, None, stored)])
                    self.assertEqual(self.tracking_steps(), self.TRACKED)
                    self.assertIn("ON CONFLICT DO NOTHING", self.event_inserts()[0][0])
                    self.assertFalse(any("user_character_images" in sql for sql in self.statements()))

    async def test_client_event_keeps_ids_only_when_both_belong_to_the_caller(self):
        both = {"character_id": CHARACTER, "image_id": IMAGE}
        asked = [(USER, UUID(CHARACTER), UUID(IMAGE))]
        for body, ownership_rows, lookups, stored in [
            (both, [{"id": IMAGE}], asked, (UUID(CHARACTER), UUID(IMAGE))),
            (both, [None], asked, (None, None)),  # another account's look, or one deleted since
            ({"character_id": CHARACTER}, [], [], (None, None)),
            ({"image_id": IMAGE}, [], [], (None, None)),
            ({"character_id": "not-an-id", "image_id": IMAGE}, [], [], (None, None)),
            ({"character_id": 12, "image_id": [IMAGE]}, [], [], (None, None)),
            ({"character_id": None, "image_id": None}, [], [], (None, None)),
        ]:
            self.rows(NO_RECENT_EVENTS, *ownership_rows)
            self.pool.cur.queries.clear()
            with self.subTest(body=body, ownership_rows=ownership_rows):
                self.assertEqual(await self.post_event(event_type="animate_handoff", source="character_page", **body), 204)
                self.assertEqual(self.stored_events(), [(USER, UUID(EVENT), "animate_handoff", *stored, "character_page")])
                self.assertEqual([params for sql, params in self.pool.cur.queries if "user_character_images" in sql], lookups)
                self.assertTrue(all("c.user_id=%s" in sql for sql in self.statements() if "user_character_images" in sql))

    async def test_client_event_route_cannot_record_saves_loads_or_unknown_types(self):
        for event_type in SERVER_TYPES + ("made_up", "", "PICKER_OPENED", " picker_opened", "x" * 5000):
            with self.subTest(event_type=event_type[:20]):
                self.assertEqual(await self.post_event(event_type=event_type, source="generator_add", character_id=CHARACTER, image_id=IMAGE), 204)
        self.assertEqual(self.pool.cur.queries, [])

    async def test_client_event_cap_counts_only_client_events_and_drops_silently(self):
        for recent, recorded in [({"last_hour": 119, "last_day": 999}, 1), ({"last_hour": 120, "last_day": 120}, 0),
                                 ({"last_hour": 500, "last_day": 500}, 0), ({"last_hour": 0, "last_day": 1000}, 0)]:
            self.rows(recent)
            self.pool.cur.queries.clear()
            with self.subTest(recent=recent):
                self.assertEqual(await self.post_event(event_type="unlinked", source="undo"), 204)
                self.assertEqual(len(self.event_inserts()), recorded)
                self.assertEqual(len(self.pool.cur.queries), 1 + 3 * recorded)
                sql, params = self.pool.cur.queries[0]
                self.assertEqual(params, (USER,))
                self.assertIn("WHERE user_id=%s AND created_at >= now()-interval '1 day'", sql)
                self.assertIn("created_at >= now()-interval '1 hour'", sql)
                for event_type in CLIENT_TYPES: self.assertIn(f"'{event_type}'", sql)
                for event_type in SERVER_TYPES: self.assertNotIn(event_type, sql)
        self.assertEqual((character_support.CLIENT_EVENTS_PER_HOUR, character_support.CLIENT_EVENTS_PER_DAY), (120, 1000))

    async def test_client_event_malformed_body_is_422_before_database_access(self):
        for body in ({"event_type": "picker_opened"}, {"event_id": "not-an-id", "event_type": "picker_opened"},
                     {"event_id": EVENT}, {"event_id": EVENT, "event_type": 7}, ["picker_opened"]):
            with self.subTest(body=body):
                status, _, _ = await request(self.app, "POST", "/characters/events", body)
                self.assertEqual(status, 422)
        self.assertEqual(self.pool.cur.queries, [])

    async def test_client_event_answers_204_when_the_database_fails(self):
        class BrokenCursor(FakeCursor):
            async def execute(self, sql, params=None): raise RuntimeError("Fixture database failure")
        self.pool.cur = BrokenCursor([])
        with self.assertLogs(level="ERROR"):
            self.assertEqual(await self.post_event(event_type="picker_opened", source="generator"), 204)
        self.assertTrue(self.pool.failed)  # the connection block saw the error, so nothing is committed

    # ---- new backend, database still without migration 073 ----

    async def test_before_migration_073_saves_and_loads_are_still_recorded_without_source(self):
        save = {"name": "Ash", "recipe": PLAIN_RECIPE, "image_base64": image_base64(), "request_id": EVENT, "source": "history"}
        for path, rows, body, event_type in [
            ("/characters", [None], save, "character_saved"),
            (f"/characters/{CHARACTER}/images", [None, {"id": CHARACTER}], save, "look_saved"),
            (self.USED, [{"id": IMAGE}], {"event_id": EVENT, "source": "generator_add"}, "loaded"),
        ]:
            self.pool.cur = PreMigrationCursor(rows)
            with self.subTest(event_type=event_type):
                with self.assertLogs(level="ERROR") as logs:
                    status, _, payload = await request(self.app, "POST", path, body)
                self.assertEqual(status, 204 if event_type == "loaded" else 201)
                self.assertFalse(self.pool.failed)
                self.assertEqual(len(logs.records), 1)
                self.assertEqual(self.tracking_steps(), self.TRACKED_WITHOUT_SOURCE)
                ids = json.loads(payload) if payload else {"id": CHARACTER, "image_id": IMAGE}
                event_id = EVENT if event_type == "loaded" else ids["image_id"]
                sql, params = self.event_inserts()[-1]
                self.assertNotIn("source", sql)
                self.assertIn("ON CONFLICT DO NOTHING", sql)
                self.assertEqual(params, (USER, UUID(event_id), event_type, UUID(ids["id"]), UUID(ids["image_id"])))
                if event_type != "loaded":
                    # The retry record was written before the savepoint, so restoring it keeps the record.
                    statements = self.statements()
                    retry_row = next(i for i, sql in enumerate(statements) if "INSERT INTO character_save_requests" in sql)
                    self.assertLess(retry_row, statements.index("SAVEPOINT character_event"))

    async def test_before_migration_073_client_events_answer_204_and_write_nothing(self):
        for event_type in CLIENT_TYPES:
            self.pool.cur = PreMigrationCursor([NO_RECENT_EVENTS, {"id": IMAGE}])
            with self.subTest(event_type=event_type):
                with self.assertLogs(level="ERROR") as logs:
                    self.assertEqual(await self.post_event(event_type=event_type, source="generator", character_id=CHARACTER, image_id=IMAGE), 204)
                self.assertFalse(self.pool.failed)
                self.assertEqual(len(logs.records), 1)
                # One refused attempt, restored, and no fallback: the old table cannot hold these types.
                self.assertEqual(self.tracking_steps(), ["SAVEPOINT character_event", "INSERT", "ROLLBACK TO SAVEPOINT character_event", "RELEASE SAVEPOINT character_event"])

    async def test_refused_event_writes_never_fail_a_save_or_a_load(self):
        save = {"name": "Ash", "recipe": PLAIN_RECIPE, "image_base64": image_base64(), "source": "history"}
        for path, rows, body, expected in [
            ("/characters", [], save, 201),
            (f"/characters/{CHARACTER}/images", [{"id": CHARACTER}], save, 201),
            (self.USED, [{"id": IMAGE}], {"event_id": EVENT}, 204),
        ]:
            self.pool.cur = PreMigrationCursor(rows, reject_all_events=True)
            with self.subTest(path=path):
                with self.assertLogs(level="ERROR") as logs:
                    status, _, _ = await request(self.app, "POST", path, body)
                self.assertEqual(status, expected)
                self.assertFalse(self.pool.failed)
                self.assertEqual(len(logs.records), 2)
                self.assertEqual(self.tracking_steps(), ["SAVEPOINT character_event", "INSERT", "ROLLBACK TO SAVEPOINT character_event",
                                                         "INSERT", "ROLLBACK TO SAVEPOINT character_event", "RELEASE SAVEPOINT character_event"])


class CharacterUsageMigrationTests(unittest.TestCase):
    def test_migration_073_matches_the_event_types_the_server_writes(self):
        # ASCII only: the PostgreSQL tests read migrations with the platform's default encoding.
        sql = (Path(__file__).resolve().parents[1] / "migrations/073_character_usage_sources.sql").read_text(encoding="ascii")
        allowed = re.search(r"CHECK \(event_type IN \(([^)]*)\)\) NOT VALID", sql)
        self.assertEqual(sorted(re.findall(r"'(\w+)'", allowed.group(1))), sorted(SERVER_TYPES + CLIENT_TYPES))
        need_ids = re.search(r"CHECK \(event_type NOT IN \(([^)]*)\)", sql)
        self.assertEqual(sorted(re.findall(r"'(\w+)'", need_ids.group(1))), sorted(SERVER_TYPES))
        self.assertEqual(character_support.SERVER_EVENT_TYPES, SERVER_TYPES)
        self.assertEqual(character_support.CLIENT_EVENT_TYPES, CLIENT_TYPES)
        self.assertNotIn("public.", sql)  # unqualified names, so the tests can run it against TEMP tables


class CharacterImageTests(unittest.TestCase):
    def test_image_is_normalized_and_thumbnail_is_bounded(self):
        stream = io.BytesIO()
        Image.new("RGB", (1700, 900), "blue").save(stream, "PNG")
        image, thumbnail = normalize_character_image(base64.b64encode(stream.getvalue()).decode())
        with Image.open(io.BytesIO(image)) as result:
            self.assertLessEqual(max(result.size), 1536)
            self.assertEqual(result.format, "WEBP")
        with Image.open(io.BytesIO(thumbnail)) as result:
            self.assertLessEqual(max(result.size), 320)

    def test_rejects_animated_or_unsupported_container(self):
        stream = io.BytesIO()
        Image.new("RGB", (20, 20)).save(stream, "GIF")
        with self.assertRaises(HTTPException): normalize_character_image(base64.b64encode(stream.getvalue()).decode())

    def test_recipe_bounds_and_client_job_fields_are_rejected(self):
        for change in [{"guidance_scale": float("inf")}, {"width": 99999}, {"queue_type": "priority"}, {"appearance": "x" * 8003}]:
            with self.assertRaises(ValidationError): CharacterRecipe(**{**RECIPE, **change})

    def test_combined_legacy_and_new_prompt_limit(self):
        CharacterRecipe(**{**RECIPE, "appearance": "a" * 6000, "scene": "s" * 2000})
        with self.assertRaises(ValidationError):
            CharacterRecipe(**{**RECIPE, "appearance": "a" * 8002, "scene": "extra"})


if __name__ == "__main__": unittest.main()
