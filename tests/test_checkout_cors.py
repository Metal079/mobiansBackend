"""Exercise CORS and real payment routes with in-memory SQL and mocked PayPal only."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import backend


async def request(method, path, data=None, token=None, extra_headers=None):
    body = json.dumps(data).encode() if data is not None else b""
    headers = [(b"origin", b"https://mobians.ai")]
    if data is not None:
        headers.append((b"content-type", b"application/json"))
    if token:
        headers.append((b"authorization", ("Bearer " + token).encode()))
    headers.extend((k.lower().encode(), v.encode()) for k, v in (extra_headers or {}).items())
    path, _, query = path.partition("?")
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": method, "scheme": "https", "path": path,
             "raw_path": path.encode(), "query_string": query.encode(), "root_path": "", "headers": headers,
             "server": ("api.test", 443), "client": ("127.0.0.1", 1234)}
    messages = []
    sent = False
    finished = asyncio.Event()

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await finished.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body"):
            finished.set()

    await asyncio.wait_for(backend.app(scope, receive, send), 5)
    start = next(m for m in messages if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], {k.decode(): v.decode() for k, v in start["headers"]}, json.loads(payload or b"null")


class FakePool:
    def __init__(self):
        self.rows = []
        self.queries = []
        self.commits = 0

    def connection(self): return self
    def cursor(self): return self
    def get_stats(self): return {}
    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    async def execute(self, sql, params=None): self.queries.append((sql, params))
    async def fetchone(self): return self.rows.pop(0)
    async def commit(self): self.commits += 1


class CheckoutCorsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = FakePool()
        self.paypal_calls = []
        self.paypal_status = 201
        self.capture = {"status": "COMPLETED", "purchase_units": [{"payments": {"captures": [{
            "id": "TEST-CAPTURE", "custom_id": json.dumps({"user_id": "owner", "package_id": "starter", "credits": 1500})
        }]}}]}
        self.package = {"id": "starter", "name": "Starter", "price_usd": 5, "credits": 1500, "description": "Starter credits"}
        owner = self

        class PayPalResponse:
            def __init__(self, capture):
                self.status = owner.paypal_status
                self.capture = capture
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def json(self):
                return owner.capture if self.capture else {"id": "TEST-ORDER", "status": "CREATED"}
            async def text(self): return "Mock provider failure"

        class PayPalSession:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            def post(self, url, **kwargs):
                owner.paypal_calls.append((url, kwargs))
                return PayPalResponse(url.endswith("/capture"))

        async def current_user(credentials=None):
            if credentials and credentials.credentials == "test-session":
                return {"user_id": "owner"}
            return None

        self.token_mock = AsyncMock(return_value="mock-paypal-access-token")
        for patcher in [
            patch.object(backend, "db_pool", self.pool),
            patch.object(backend, "CREDIT_PACKAGES", {"starter": self.package}),
            patch.object(backend, "get_current_user", current_user),
            patch.object(backend, "get_paypal_access_token", self.token_mock),
            patch.object(backend.aiohttp, "ClientSession", PayPalSession),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_preflights_cache_permission_and_do_not_execute_payments(self):
        for path in ["/models", "/credit-packages", "/get_job_status/", "/paypal/create-order", "/paypal/capture-order"]:
            status, headers, _ = await request("OPTIONS", path, extra_headers={
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            })
            self.assertEqual(status, 200)
            self.assertEqual(headers["access-control-max-age"], "600")
            self.assertEqual(headers["access-control-allow-origin"], "*")
            self.assertIn("x-request-id", headers)
        self.assertEqual(self.paypal_calls, [])
        self.assertEqual(self.pool.queries, [])

    async def test_preflights_name_the_requested_headers_so_signed_in_requests_are_cached(self):
        # "*" does not cover Authorization, so browsers would not cache it and preflight every request.
        status, headers, _ = await request("OPTIONS", "/get_job_status/", extra_headers={
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type,ngsw-bypass",
        })
        self.assertEqual(status, 200)
        self.assertEqual(headers["access-control-allow-headers"], "authorization,content-type,ngsw-bypass")
        self.assertEqual(headers["vary"], "Access-Control-Request-Headers")
        self.assertEqual(headers["access-control-max-age"], "600")

        for asked in [None, "", "authorization, content-type\x7f", "x" * 1100, "content-type;evil"]:
            extra = {"Access-Control-Request-Method": "POST"}
            if asked is not None:
                extra["Access-Control-Request-Headers"] = asked
            _, headers, _ = await request("OPTIONS", "/get_job_status/", extra_headers=extra)
            self.assertEqual(headers["access-control-allow-headers"], "*", asked)

        # Ordinary responses keep the old headers; only preflights name them.
        _, headers, _ = await request("GET", "/credit-packages")
        self.assertEqual(headers["access-control-allow-headers"], "*")
        self.assertNotIn("Access-Control-Request-Headers", headers.get("vary", ""))

    async def test_public_packages_are_identical_with_and_without_login(self):
        for token in [None, "test-session"]:
            status, headers, data = await request("GET", "/credit-packages", token=token)
            self.assertEqual(status, 200)
            self.assertEqual(data["packages"], [self.package])
            self.assertNotIn("access-control-max-age", headers)
        self.assertEqual(self.paypal_calls, [])

    async def test_cached_preflight_does_not_bypass_checkout_authentication(self):
        for path, data in [("/paypal/create-order", {"package_id": "starter"}),
                           ("/paypal/capture-order", {"order_id": "TEST-ORDER"})]:
            await request("OPTIONS", path)
            for token in [None, "invalid-session"]:
                status, headers, _ = await request("POST", path, data, token)
                self.assertEqual(status, 401)
                self.assertEqual(headers["access-control-allow-origin"], "*")
                self.assertNotIn("access-control-max-age", headers)
        self.token_mock.assert_not_awaited()
        self.assertEqual(self.paypal_calls, [])

    async def test_create_order_uses_server_price_and_owner(self):
        status, _, data = await request("POST", "/paypal/create-order",
                                       {"package_id": "starter", "price_usd": 0.01, "credits": 999999}, "test-session")
        self.assertEqual(status, 200)
        self.assertEqual(data["order_id"], "TEST-ORDER")
        sent = self.paypal_calls[0][1]
        unit = sent["json"]["purchase_units"][0]
        self.assertEqual(unit["amount"], {"currency_code": "USD", "value": "5.00"})
        self.assertEqual(json.loads(unit["custom_id"]), {"user_id": "owner", "package_id": "starter", "credits": 1500})
        self.assertEqual(sent["headers"]["Authorization"], "Bearer mock-paypal-access-token")

    async def test_unknown_package_does_not_contact_paypal(self):
        status, _, _ = await request("POST", "/paypal/create-order", {"package_id": "missing"}, "test-session")
        self.assertEqual(status, 400)
        self.token_mock.assert_not_awaited()
        self.assertEqual(self.paypal_calls, [])

    async def test_capture_updates_only_the_authenticated_owners_balance(self):
        self.pool.rows = [None, (1600,)]
        status, _, data = await request("POST", "/paypal/capture-order", {"order_id": "TEST-ORDER"}, "test-session")
        self.assertEqual(status, 200)
        self.assertEqual(data["credits_added"], 1500)
        self.assertEqual(data["new_balance"], 1600)
        updates = [(sql, args) for sql, args in self.pool.queries if "UPDATE users" in sql]
        self.assertEqual(updates[0][1], (1500, "owner"))
        self.assertEqual(self.pool.commits, 1)

    async def test_duplicate_capture_does_not_add_credits_twice(self):
        self.pool.rows = [(1,), (1600,)]
        status, _, data = await request("POST", "/paypal/capture-order", {"order_id": "TEST-ORDER"}, "test-session")
        self.assertEqual(status, 200)
        self.assertEqual(data["new_balance"], 1600)
        self.assertFalse(any("UPDATE users" in sql or "INSERT INTO" in sql for sql, _ in self.pool.queries))

    async def test_foreign_order_does_not_credit_account(self):
        self.capture["purchase_units"][0]["payments"]["captures"][0]["custom_id"] = json.dumps(
            {"user_id": "another-owner", "package_id": "starter", "credits": 1500})
        status, _, _ = await request("POST", "/paypal/capture-order", {"order_id": "TEST-ORDER"}, "test-session")
        self.assertEqual(status, 403)
        self.assertEqual(self.pool.queries, [])

    async def test_provider_failure_and_incomplete_capture_do_not_credit_account(self):
        self.paypal_status = 503
        status, _, _ = await request("POST", "/paypal/capture-order", {"order_id": "TEST-ORDER"}, "test-session")
        self.assertEqual(status, 500)
        self.paypal_status = 201
        self.capture["status"] = "PENDING"
        status, _, _ = await request("POST", "/paypal/capture-order", {"order_id": "TEST-ORDER"}, "test-session")
        self.assertEqual(status, 400)
        self.assertEqual(self.pool.queries, [])


if __name__ == "__main__":
    unittest.main()
