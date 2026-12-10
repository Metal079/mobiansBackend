import unittest
import gzip
import json
from datetime import datetime
from unittest.mock import AsyncMock, patch

import backend


class _LoraCursor:
    row = {
        "id": 1,
        "name": "LoRA",
        "version": "v1",
        "base_model": "Pony",
        "download_url": "https://example.test/lora",
        "is_nsfw": False,
        "is_minor": False,
        "creator": "creator",
        "description": "description",
        "version_description": "version description",
        "tags": ["tag"],
        "who_added": "tester",
        "status": "downloaded",
        "trigger_words": ["trigger"],
        "date_added": datetime(2026, 1, 1),
        "hashes": {"hash": "abc"},
        "image_url": "https://example.test/image.png",
        "file_path": "/tmp/lora.safetensors",
        "uses": 5,
        "is_active": True,
        "last_used_date": datetime(2026, 1, 2),
        "version_id": 123,
    }

    def __init__(self):
        self.execute_calls = 0
        self.queries = []
        self.columns = backend._loras_select_columns("summary")
        self.description = [(column,) for column in self.columns]

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, query, params=None):
        self.execute_calls += 1
        self.queries.append(query)
        fields = "full" if "download_url" in query else "summary"
        self.columns = backend._loras_select_columns(fields)
        self.description = [(column,) for column in self.columns]

    async def fetchall(self):
        return [tuple(self.row[column] for column in self.columns)]


class _LoraConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return self._cursor


class _LoraPool:
    def __init__(self, connection):
        self._connection = connection

    def connection(self):
        return self._connection

    def get_stats(self):
        return {}


class _HydrateCursor:
    def __init__(self):
        self.execute_calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, query, params=None):
        self.execute_calls += 1

    async def fetchall(self):
        return [
            (
                1,
                123,
                "LoRA",
                "v1",
                "Pony",
                ["trigger"],
                "https://example.test/image.png",
                "/tmp/lora.safetensors",
            )
        ]


class _Request:
    def __init__(self, headers=None):
        self.headers = headers or {}


class RuntimeDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        backend.loras_response_cache.clear()
        backend.loras_cache_locks.clear()
        backend.loras_cache_refresh_tasks.clear()
        backend.loras_cache_generation = 0

    def test_redact_token_keeps_only_short_edges(self):
        self.assertEqual(backend._redact_token("abcdefghijklmnopqrstuvwxyz"), "abcd...wxyz")
        self.assertEqual(backend._redact_token("short"), "<redacted>")
        self.assertEqual(backend._redact_token(""), "<empty>")

    async def test_send_webpush_uses_configured_timeout(self):
        calls = []

        def fake_webpush(**kwargs):
            calls.append(kwargs)

        with patch.object(backend, "VAPID_PRIVATE_KEY", "private-key"), patch.object(
            backend, "WEBPUSH_TIMEOUT_SECONDS", 3.5
        ), patch.object(backend, "webpush", fake_webpush):
            sent = await backend._send_webpush(
                endpoint="https://push.example.test/subscription",
                p256dh="p256dh",
                auth="auth",
                payload={"notification": {"title": "ready"}},
            )

        self.assertTrue(sent)
        self.assertEqual(calls[0]["timeout"], 3.5)
        self.assertEqual(calls[0]["ttl"], backend.WEBPUSH_TTL_SECONDS)

    async def test_get_loras_uses_short_response_cache(self):
        cursor = _LoraCursor()
        pool = _LoraPool(_LoraConnection(cursor))

        with patch.object(backend, "db_pool", pool), patch.object(backend, "LORAS_CACHE_TTL_SECONDS", 60):
            first = await backend.get_loras(_Request(), "active")
            second = await backend.get_loras(_Request(), "active")

        self.assertEqual(cursor.execute_calls, 1)
        self.assertEqual(first.headers["X-Loras-Cache"], "miss")
        self.assertEqual(first.headers["X-Loras-Fields"], "summary")
        self.assertEqual(second.headers["X-Loras-Cache"], "hit")
        self.assertEqual(first.body, second.body)
        first_row = json.loads(first.body)[0]
        self.assertIn("trigger_words", first_row)
        self.assertIn("image_url", first_row)
        self.assertIn("file_path", first_row)
        self.assertNotIn("description", first_row)
        self.assertNotIn("hashes", first_row)

    async def test_get_loras_serves_precompressed_gzip_cache(self):
        cursor = _LoraCursor()
        pool = _LoraPool(_LoraConnection(cursor))
        request = _Request({"accept-encoding": "gzip, br"})

        with patch.object(backend, "db_pool", pool), patch.object(backend, "LORAS_CACHE_TTL_SECONDS", 60):
            first = await backend.get_loras(request, "active")
            second = await backend.get_loras(request, "active")

        self.assertEqual(cursor.execute_calls, 1)
        self.assertEqual(first.headers["Content-Encoding"], "gzip")
        self.assertEqual(second.headers["X-Loras-Cache"], "hit")
        self.assertEqual(first.body, second.body)
        self.assertIn(b'"name":"LoRA"', gzip.decompress(first.body))

    async def test_get_loras_full_fields_remain_available_for_admin(self):
        cursor = _LoraCursor()
        pool = _LoraPool(_LoraConnection(cursor))

        with patch.object(backend, "db_pool", pool), patch.object(backend, "LORAS_CACHE_TTL_SECONDS", 60):
            response = await backend.get_loras(_Request(), "all", "full")

        row = json.loads(response.body)[0]
        self.assertEqual(response.headers["X-Loras-Fields"], "full")
        self.assertEqual(response.headers["X-Loras-Cache"], "bypass")
        self.assertEqual(response.headers["Cache-Control"], "private, no-store")
        self.assertEqual(response.headers["Pragma"], "no-cache")
        self.assertEqual(response.headers["Expires"], "0")
        self.assertIn("description", row)
        self.assertIn("hashes", row)
        self.assertIn("download_url", row)

    async def test_get_loras_full_fields_bypass_backend_cache(self):
        cursor = _LoraCursor()
        pool = _LoraPool(_LoraConnection(cursor))

        with patch.object(backend, "db_pool", pool), patch.object(backend, "LORAS_CACHE_TTL_SECONDS", 60):
            await backend.get_loras(_Request(), "all", "full")
            await backend.get_loras(_Request(), "all", "full")

        self.assertEqual(cursor.execute_calls, 2)
        self.assertEqual(backend.loras_response_cache, {})

    def test_invalidate_loras_response_cache_clears_cached_rows(self):
        backend.loras_response_cache[("active", "summary")] = {"body": b"[]"}
        backend.loras_response_cache[("all", "full")] = {"body": b"[]"}

        backend._invalidate_loras_response_cache("test")

        self.assertEqual(backend.loras_response_cache, {})
        self.assertEqual(backend.loras_cache_generation, 1)

    async def test_stale_loras_refresh_does_not_repopulate_after_invalidation(self):
        stale_generation = backend.loras_cache_generation
        backend._invalidate_loras_response_cache("test")

        with patch.object(
            backend,
            "_build_loras_response_body",
            AsyncMock(return_value=(b"[]", gzip.compress(b"[]"), 0, 1.0, 1.0, 1.0)),
        ):
            await backend._refresh_loras_cache("active", "summary", "test", stale_generation)

        self.assertEqual(backend.loras_response_cache, {})

    async def test_hydrate_generation_loras_adds_missing_file_path(self):
        cursor = _HydrateCursor()
        pool = _LoraPool(_LoraConnection(cursor))

        with patch.object(backend, "db_pool", pool):
            loras = await backend.hydrate_generation_loras([{"version_id": 123, "strength": 0.8}])

        self.assertEqual(cursor.execute_calls, 1)
        self.assertEqual(loras[0]["file_path"], "/tmp/lora.safetensors")
        self.assertEqual(loras[0]["name"], "LoRA")
        self.assertEqual(loras[0]["version"], "v1")
        self.assertEqual(loras[0]["strength"], 0.8)


if __name__ == "__main__":
    unittest.main()
