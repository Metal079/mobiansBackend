"""Exercise real ASGI diagnostics routes against an isolated DB adapter (no production writes)."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
import httpx

import backend
from history_diagnostics import sanitize_report


USER_ID = "00000000-0000-4000-8000-000000000001"


def report():
    return {
        "eventId": str(uuid4()), "sessionId": str(uuid4()), "operation": "history.save",
        "error": {"name": "QuotaExceededError", "message": "secret prompt", "stack": "https://secret/?token=secret"},
        "context": {"dbState": "open", "savedCount": 0, "imageCount": 42, "prompt": "secret prompt"},
        "browser": {"userAgent": "Mozilla/5.0 (Linux; Android 14) Chrome/130.0", "online": True, "visibility": "visible", "viewportWidth": 390},
        "storage": {"usage": 500000, "quota": 500000, "persisted": False},
        "build": "main-ABC123.js", "authToken": "secret-token", "image": "data:image/png;base64,secret",
    }


class FakeDatabase:
    def __init__(self):
        self.statements = []
        self.counts = (0, 0)
        self.rows = []
        self.commits = 0

    @asynccontextmanager
    async def connection(self, _label):
        yield self

    @asynccontextmanager
    async def cursor(self):
        yield self

    async def execute(self, sql, params=None):
        self.statements.append((sql, params))

    async def fetchone(self):
        return self.counts

    async def fetchall(self):
        return self.rows

    async def commit(self):
        self.commits += 1


class HistoryDiagnosticHttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.database = FakeDatabase()
        guard = patch.object(backend, "db_connection", self.database.connection)
        guard.start()
        self.addCleanup(guard.stop)
        backend.app.dependency_overrides[backend.require_auth] = lambda: {"user_id": USER_ID}
        self.addCleanup(backend.app.dependency_overrides.pop, backend.require_auth, None)
        self.addCleanup(backend.app.dependency_overrides.pop, backend.require_admin, None)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend.app), base_url="http://diagnostics.test")
        self.addAsyncCleanup(self.client.aclose)

    async def test_accepted_report_uses_authenticated_owner_and_sanitizes_content(self):
        body = report()
        body["user_id"] = "spoofed-user"
        response = await self.client.post("/history/diagnostics", json=body)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), {"accepted": True})
        inserts = [params for sql, params in self.database.statements if "INSERT INTO" in sql]
        self.assertEqual(len(inserts), 1)
        params = inserts[0]
        self.assertEqual(params[:5], (USER_ID, body["eventId"], body["sessionId"], "history.save", "QuotaExceededError"))
        details = json.loads(params[-1])
        self.assertEqual(details["error"], {"name": "QuotaExceededError", "message": "Browser storage quota exceeded."})
        self.assertEqual(details["context"], {"imageCount": 42, "savedCount": 0, "dbState": "open"})
        self.assertEqual(details["storage"]["quota"], 500000)
        self.assertNotIn("secret", params[-1])
        self.assertEqual(self.database.commits, 1)
        self.assertTrue(any("pg_advisory_xact_lock" in sql for sql, _ in self.database.statements))
        self.assertTrue(any("INTERVAL '30 days'" in sql for sql, _ in self.database.statements))

    async def test_missing_authentication_is_rejected_before_database_write(self):
        del backend.app.dependency_overrides[backend.require_auth]
        response = await self.client.post("/history/diagnostics", json=report())
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.database.statements, [])

    async def test_recovery_and_page_activity_facts_survive_database_storage(self):
        body = report()
        body['context'].update(recovered=True, backgroundedDuringRequest=False, offlineDuringRequest=True)
        response = await self.client.post('/history/diagnostics', json=body)
        self.assertEqual(response.status_code, 202)
        params = next(params for sql, params in self.database.statements if 'INSERT INTO' in sql)
        context = json.loads(params[-1])['context']
        self.assertIs(context['recovered'], True)
        self.assertIs(context['backgroundedDuringRequest'], False)
        self.assertIs(context['offlineDuringRequest'], True)
        body['context']['recovered'] = 'secret prompt'
        self.assertNotIn('recovered', sanitize_report(body)[-1]['context'])

    async def test_request_size_and_invalid_operation_rejected(self):
        response = await self.client.post("/history/diagnostics", content="x" * 8193)
        self.assertEqual(response.status_code, 413)
        for invalid in ([], "secret prompt", None):
            body = report(); body["operation"] = invalid
            response = await self.client.post("/history/diagnostics", json=body)
            self.assertEqual(response.status_code, 400)
        response = await self.client.post("/history/diagnostics", content="{")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.database.statements, [])

    async def test_rate_limit_prevents_insert(self):
        for counts in ((20, 20), (0, 100)):
            self.database.counts = counts
            response = await self.client.post("/history/diagnostics", json=report())
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["retry-after"], "600")
        self.assertFalse(any("INSERT INTO" in sql for sql, _ in self.database.statements))
        self.assertEqual(self.database.commits, 0)

    async def test_database_outage_does_not_leak_error_or_claim_success(self):
        with patch.object(backend, "db_connection", side_effect=RuntimeError("secret database credential")):
            response = await self.client.post("/history/diagnostics", json=report())
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret", response.text)

    async def test_admin_read_requires_admin_and_is_bounded(self):
        async def forbidden():
            raise HTTPException(403, "Admin access denied")
        backend.app.dependency_overrides[backend.require_admin] = forbidden
        response = await self.client.get("/admin/history/diagnostics")
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.database.statements, [])
        backend.app.dependency_overrides[backend.require_admin] = lambda: {"user_id": USER_ID}
        self.database.rows = [(1, USER_ID, str(uuid4()), "history.save", "Error", {}, datetime.now(timezone.utc))]
        response = await self.client.get(f"/admin/history/diagnostics?user_id={USER_ID}&limit=10&before_id=3")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(len(response.json()["reports"]), 1)
        sql, params = self.database.statements[-1]
        self.assertEqual(params, (USER_ID, USER_ID, 3, 3, 10))
        self.assertIn("INTERVAL '30 days'", sql)
        response = await self.client.get("/admin/history/diagnostics?limit=101")
        self.assertEqual(response.status_code, 422)


class HistoryDiagnosticSanitizationTests(unittest.TestCase):
    def test_transport_correlation_is_whitelisted_and_unsupported_storage_is_specific(self):
        body = report()
        body['error']['name'] = 'NotSupportedError'
        body['context'].update(requestId='request-123456', requestDurationMs=15000, retryCount=1,
            requestMethod='GET', responseSource='gateway-or-network', serviceWorkerBypassed=True, includeBlobs=False,
            requestHeaders={'Authorization': 'secret'})
        details = sanitize_report(body)[-1]
        self.assertEqual(details['error']['name'], 'NotSupportedError')
        self.assertEqual(details['context']['requestId'], 'request-123456')
        self.assertEqual(details['context']['requestDurationMs'], 15000)
        self.assertNotIn('requestHeaders', details['context'])
        body['context'].update(requestId='https://private/?token=secret', responseSource='private')
        details = sanitize_report(body)[-1]
        self.assertNotIn('requestId', details['context'])
        self.assertNotIn('responseSource', details['context'])

    def test_untrusted_fields_cannot_store_urls_unknown_errors_or_unbounded_numbers(self):
        body = report()
        body["error"]["name"] = "secret prompt"
        body["context"].update(imageCount=-1, savedCount=True, cloudCount=10 ** 1000, dbState="secret")
        body["browser"].update(userAgent="https://site/?token=secret", language="x" * 33, viewportWidth=float("inf"))
        body["storage"].update(usage="secret", quota=float("nan"))
        body["build"] = "https://site/main.js?token=secret"
        details = sanitize_report(body)[-1]
        self.assertEqual(details["error"]["name"], "Error")
        self.assertEqual(details["context"], {})
        self.assertEqual(details["storage"], {"persisted": False})
        self.assertNotIn("build", details)
        self.assertNotIn("userAgent", details["browser"])
        self.assertNotIn("secret", json.dumps(details))


if __name__ == "__main__":
    unittest.main()
