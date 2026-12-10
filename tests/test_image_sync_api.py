"""Exercise history HTTP routes with an isolated DB adapter; no production writes."""
import base64
import json
from datetime import datetime
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import backend


class SyncDatabase:
    def __init__(self, count, existing=False):
        self.count = count
        self.existing = existing
        self.queries = []
        self.query = ""
        self.commits = 0

    def connection(self):
        return self

    def cursor(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, query, params=None):
        self.query = query
        self.queries.append((query, params))

    async def fetchone(self):
        if "AS images_in_cloud" in self.query:
            return (self.count, datetime(2026, 10, 19), [])
        if "COUNT(*)" in self.query:
            return (self.count,)
        return (1,) if self.existing else None

    async def commit(self):
        self.commits += 1


class ImageSyncApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        backend.app.dependency_overrides[backend.require_auth] = lambda: {"user_id": "test-owner"}
        self.addCleanup(backend.app.dependency_overrides.pop, backend.require_auth, None)
        self.payload = {"image_uuid": "fixture", "width": 1, "height": 1, "aspect_ratio": "1:1",
                        "is_favorite": True, "image_blob": base64.b64encode(b"fixture").decode()}
        guard = patch.object(backend, "validate_attribution", AsyncMock(return_value=None))
        guard.start()
        self.addCleanup(guard.stop)

    async def http(self, method, path, payload=None):
        body = json.dumps(payload).encode() if payload else b""
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
                 "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
                 "headers": [(b"host", b"history.test"), (b"content-type", b"application/json")],
                 "client": ("127.0.0.1", 12345), "server": ("history.test", 80)}
        messages = []
        consumed = False
        async def receive():
            nonlocal consumed
            if consumed:
                return {"type": "http.disconnect"}
            consumed = True
            return {"type": "http.request", "body": body, "more_body": False}
        async def send(message):
            messages.append(message)
        await backend.app(scope, receive, send)
        status = next(message["status"] for message in messages if message["type"] == "http.response.start")
        body = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
        return SimpleNamespace(status_code=status, json=lambda: json.loads(body))

    async def upload(self, count, existing=False):
        database = SyncDatabase(count, existing)
        with patch.object(backend, "db_pool", database):
            response = await self.http("POST", "/history/sync/image", self.payload)
        return response, database

    async def test_status_reports_1500_image_quota(self):
        with patch.object(backend, "db_pool", SyncDatabase(1000)):
            response = await self.http("GET", "/history/sync/status")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["quota_limit"], 1500)

    async def test_old_limit_and_last_new_slot_are_accepted_with_user_scoped_lock(self):
        for count in (1000, 1499):
            response, database = await self.upload(count)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(database.commits, 1)
            self.assertIn("FOR UPDATE", database.queries[0][0])
            self.assertEqual(database.queries[0][1], ("test-owner",))
            self.assertFalse(any("DELETE" in query for query, _ in database.queries))

    async def test_new_image_at_1500_is_rejected_without_evicting_existing_images(self):
        response, database = await self.upload(1500)
        self.assertEqual(response.status_code, 400)
        self.assertIn("1500", response.json()["detail"])
        self.assertEqual(database.commits, 0)
        self.assertFalse(any("INSERT" in query or "DELETE" in query for query, _ in database.queries))

    async def test_existing_image_can_still_be_updated_when_quota_is_full(self):
        response, database = await self.upload(1500, existing=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(database.commits, 1)

    async def test_delete_removes_only_the_authenticated_users_backup(self):
        database = SyncDatabase(30, existing=True)
        with patch.object(backend, "db_pool", database):
            response = await self.http("DELETE", "/history/sync/image/unstarred")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        query, params = database.queries[0]
        self.assertIn("DELETE FROM user_synced_images", query)
        self.assertIn("user_id = %s", query)
        self.assertEqual(params, ("test-owner", "unstarred"))
        self.assertEqual(database.commits, 1)

    async def test_delete_missing_backup_returns_404_for_idempotent_client_retry(self):
        with patch.object(backend, "db_pool", SyncDatabase(0)):
            response = await self.http("DELETE", "/history/sync/image/already-removed")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
