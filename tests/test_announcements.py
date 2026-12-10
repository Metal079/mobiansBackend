""""What's new" posts: validation, who may do what, publishing options and push delivery. Fakes only."""
import io
import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from starlette.requests import Request
from PIL import Image
from urllib3.filepost import encode_multipart_formdata

import announcements
import backend
from announcements import build_discord_message, build_news_push, clean_post
from test_checkout_cors import request

ADMIN = {"user_id": "11111111-1111-4111-8111-111111111111", "discord_user_id": "1"}
WHEN = datetime(2026, 11, 13, 18, 0, tzinfo=timezone.utc)


def row(post_id=7, title="Krea 2 is here", body="A new model.", link=None, label=None, status="published",
        published=WHEN, send_push=False, to_discord=False, discord_at=None, body_html=None):
    return (post_id, title, body, link, label, status, published, send_push, to_discord, discord_at, WHEN, WHEN, body_html)


class Cursor:
    def __init__(self, fetchone=None, fetchall=None):
        self.calls, self._one, self._all = [], list(fetchone or []), list(fetchall or [])

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    async def execute(self, sql, params=None): self.calls.append((" ".join(sql.split()), params))
    async def fetchone(self): return self._one.pop(0) if self._one else None
    async def fetchall(self): return self._all.pop(0) if self._all else []

    def statements(self, fragment):
        return [(sql, params) for sql, params in self.calls if fragment in sql]


class Connection:
    def __init__(self, cursor):
        self._cursor, self.commits, self.rollbacks = cursor, 0, 0

    def connection(self, *args, **kwargs): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    def cursor(self): return self._cursor
    async def commit(self): self.commits += 1
    async def rollback(self): self.rollbacks += 1


class ValidationTests(unittest.TestCase):
    def test_a_post_is_trimmed_plain_text_with_an_optional_safe_link(self):
        self.assertEqual(clean_post({"title": "  New model  ", "body": "Try it.\n", "link_url": "/video", "link_label": " Open "}),
                         {"title": "New model", "body": "Try it.", "link_url": "/video", "link_label": "Open"})
        self.assertEqual(clean_post({"title": "T", "body": "B"}), {"title": "T", "body": "B", "link_url": None, "link_label": None})
        self.assertEqual(clean_post({"title": "T", "body": "B", "link_url": "https://discord.gg/mobians"})["link_url"], "https://discord.gg/mobians")

    def test_bad_posts_are_refused_with_a_message_for_the_admin(self):
        for bad, words in [({"body": "B"}, "title cannot be empty"), ({"title": "  ", "body": "B"}, "title cannot be empty"),
                           ({"title": "T"}, "body cannot be empty"), ({"title": "T" * 121, "body": "B"}, "at most 120"),
                           ({"title": "T", "body": "B" * 4001}, "at most 4,000"), ({"title": 5, "body": "B"}, "must be text"),
                           ({"title": "T", "body": "B", "link_url": "javascript:alert(1)"}, "must start with https://"),
                           ({"title": "T", "body": "B", "link_url": "http://insecure.example"}, "must start with https://"),
                           ({"title": "T", "body": "B", "link_url": "//evil.example"}, "must start with https://"),
                           ("not a post", "Expected a post")]:
            with self.assertRaises(HTTPException) as error:
                clean_post(bad)
            self.assertEqual(error.exception.status_code, 400)
            self.assertIn(words, error.exception.detail)

    def test_an_edit_may_change_just_one_field(self):
        self.assertEqual(clean_post({"body": "Fixed typo"}, partial=True), {"body": "Fixed typo", "body_html": None})
        self.assertEqual(clean_post({"link_url": ""}, partial=True), {"link_url": None})
        with self.assertRaises(HTTPException):
            clean_post({"title": ""}, partial=True)

    def test_a_news_push_is_short_replaceable_and_can_be_turned_off(self):
        note = build_news_push(7, "Krea 2 is here", "word " * 100, "https://mobians.ai/", "https://api.mobians.ai", "tokenA1234567890x")["notification"]
        self.assertEqual(note["title"], "Krea 2 is here")
        self.assertLessEqual(len(note["body"]), 140)
        self.assertTrue(note["body"].endswith("…"))
        self.assertEqual(note["tag"], "news")
        self.assertEqual(note["actions"], [{"action": "mute", "title": "Turn off news"}])
        self.assertEqual(note["data"], {
            "url": "https://mobians.ai/?push=news&news=7", "category": "news", "announcementId": 7,
            "onActionClick": {
                "default": {"operation": "focusLastFocusedOrOpen", "url": "https://mobians.ai/?push=news&news=7"},
                "mute": {"operation": "sendRequest", "url": "https://api.mobians.ai/push/mute?t=tokenA1234567890x&c=news"},
            }})

    def test_a_discord_post_can_never_ping_anyone(self):
        message = build_discord_message("Hello @everyone", "Body <@&123>", "/video", "https://mobians.ai/")
        self.assertEqual(message["allowed_mentions"], {"parse": []})
        self.assertEqual(message["content"], "**Hello @everyone**\nBody <@&123>\nhttps://mobians.ai/video")
        self.assertLessEqual(len(build_discord_message("T", "x" * 5000, None, "https://mobians.ai/")["content"]), 2000)


class RouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_attached_files_must_decode_and_are_referenced_by_their_stored_ids(self):
        key = "c65ba271-cd6c-47b4-9899-b72ba418a014"
        draft = {"title": "Hi", "body": "Picture", "body_html": f'<img src="/announcement-images/{key}" alt="Picture">'}

        async def read(data):
            payload, content_type = encode_multipart_formdata({
                "post": json.dumps(draft), key: ("picture.png", data, "image/png")})
            async def receive():
                return {"type": "http.request", "body": payload, "more_body": False}
            req = Request({"type": "http", "headers": [(b"content-type", content_type.encode())]}, receive)
            return await announcements._read_draft(req)

        png = io.BytesIO()
        Image.new("RGBA", (16, 12)).save(png, "PNG")
        post, images = await read(png.getvalue())
        ident, stored = next(iter(images.items()))
        self.assertIn(str(ident), post["body_html"])
        self.assertNotIn(key, post["body_html"])
        with Image.open(io.BytesIO(stored)) as image:
            self.assertEqual((image.format, image.size), ("WEBP", (16, 12)))
        with self.assertRaises(HTTPException) as invalid:
            await read(b"invalid")
        self.assertEqual(invalid.exception.status_code, 400)

    def use(self, cursor, admin=True):
        connection = Connection(cursor)
        patcher = patch.object(backend, "db_connection", connection.connection)
        patcher.start(); self.addCleanup(patcher.stop)
        if admin:
            backend.app.dependency_overrides[backend.require_admin] = lambda: ADMIN
            self.addCleanup(backend.app.dependency_overrides.pop, backend.require_admin, None)
        return connection

    async def test_anyone_can_read_published_posts_without_admin_details(self):
        cursor = Cursor(fetchall=[[row(link="/video", label="Try video")]])
        self.use(cursor, admin=False)
        status, headers, body = await request("GET", "/announcements")
        self.assertEqual(status, 200)
        self.assertEqual(headers["cache-control"], "public, max-age=300")
        self.assertEqual(body["announcements"], [{"id": 7, "title": "Krea 2 is here", "body": "A new model.", "link_url": "/video",
                                                  "link_label": "Try video", "published_at": WHEN.isoformat()}])
        self.assertIn("WHERE status = 'published' ORDER BY published_at DESC", cursor.calls[0][0])

    async def test_only_admins_can_write(self):
        self.use(Cursor(), admin=False)
        with patch.object(backend, "get_current_user", AsyncMock(return_value=None)):
            for method, path in [("GET", "/admin/announcements"), ("POST", "/admin/announcements"),
                                 ("PATCH", "/admin/announcements/7"), ("POST", "/admin/announcements/7/publish"),
                                 ("POST", "/admin/announcements/7/archive"), ("DELETE", "/admin/announcements/7")]:
                status, _, _ = await request(method, path, {"title": "T", "body": "B"})
                self.assertIn(status, (401, 403), path)

    async def test_an_admin_creates_a_draft_then_edits_it(self):
        cursor = Cursor(fetchone=[row(status="draft", published=None), row(status="draft", published=None, body="Edited")])
        connection = self.use(cursor)
        status, _, body = await request("POST", "/admin/announcements", {"title": "Krea 2 is here", "body": "A new model."}, token="t")
        self.assertEqual((status, body["announcement"]["status"]), (200, "draft"))
        self.assertEqual(cursor.calls[0][1], ("Krea 2 is here", "A new model.", None, None, ADMIN["user_id"], None))
        status, _, body = await request("PATCH", "/admin/announcements/7", {"body": "Edited"}, token="t")
        self.assertEqual((status, body["announcement"]["body"]), (200, "Edited"))
        self.assertIn("SET body = %s, body_html = %s, updated_at = NOW() WHERE id = %s", cursor.calls[1][0])
        self.assertEqual(connection.commits, 2)
        status, _, body = await request("POST", "/admin/announcements", {"title": "", "body": "B"}, token="t")
        self.assertEqual(status, 400)

    async def test_formatted_body_is_saved_and_returned_with_plain_text(self):
        html = "<strong>Fresh</strong>"
        formatted = row(body="Fresh", body_html=html)
        cursor = Cursor(fetchone=[formatted], fetchall=[[formatted]])
        self.use(cursor)
        status, _, saved = await request("POST", "/admin/announcements", {"title": "Update", "body": "Fresh", "body_html": html}, token="t")
        self.assertEqual((status, saved["announcement"]["body_html"], cursor.calls[0][1][-1]), (200, html, html))
        status, _, feed = await request("GET", "/announcements")
        self.assertEqual((status, feed["announcements"][0]["body"], feed["announcements"][0]["body_html"]), (200, "Fresh", html))
        for change in [{"body_html": html}, {"body_html": "X" * 64001, "body": "Fresh"}]:
            status, _, _ = await request("PATCH", "/admin/announcements/7", change, token="t")
            self.assertEqual(status, 400)

    async def test_publishing_without_options_only_makes_it_visible(self):
        cursor = Cursor(fetchone=[row()])
        self.use(cursor)
        status, _, body = await request("POST", "/admin/announcements/7/publish", {}, token="t")
        self.assertEqual((status, body["push"], body["discord"]), (200, "not_requested", "not_requested"))
        self.assertEqual(len(cursor.calls), 1)
        self.assertEqual(cursor.calls[0][1], (False, False, 7))
        self.assertIn("published_at = COALESCE(published_at, NOW())", cursor.calls[0][0])

    async def test_a_second_news_push_within_72_hours_is_refused_before_anything_changes(self):
        cursor = Cursor(fetchone=[("Yesterday's news",)])
        connection = self.use(cursor)
        status, _, body = await request("POST", "/admin/announcements/7/publish", {"send_push": True}, token="t")
        self.assertEqual(status, 409)
        self.assertIn("Yesterday's news", body["detail"])
        self.assertIn("72 hours", body["detail"])
        self.assertEqual(len(cursor.calls), 1)
        self.assertIn("INTERVAL '72 hours'", cursor.calls[0][0])
        self.assertEqual(connection.commits, 0)

    async def test_a_push_is_queued_for_the_delivery_task(self):
        cursor = Cursor(fetchone=[None, row(send_push=True)])
        self.use(cursor)
        status, _, body = await request("POST", "/admin/announcements/7/publish", {"send_push": True}, token="t")
        self.assertEqual((status, body["push"]), (200, "queued"))
        self.assertEqual(cursor.calls[1][1], (True, False, 7))

    async def test_discord_is_posted_once_and_a_failure_can_be_retried(self):
        with patch.dict(os.environ, {"DISCORD_ANNOUNCE_WEBHOOK_URL": "https://discord.test/webhook"}):
            post = AsyncMock(return_value=True)
            with patch.object(announcements, "post_to_discord", post):
                cursor = Cursor(fetchone=[row(to_discord=True), (7,)])
                self.use(cursor)
                _, _, body = await request("POST", "/admin/announcements/7/publish", {"post_to_discord": True}, token="t")
                self.assertEqual(body["discord"], "posted")
                post.assert_awaited_once()
                self.assertEqual(post.await_args.args[0], "https://discord.test/webhook")
                self.assertEqual(post.await_args.args[1]["allowed_mentions"], {"parse": []})
                self.assertEqual(len(cursor.statements("SET discord_posted_at = NOW() WHERE id = %s AND discord_posted_at IS NULL")), 1)

                # Already posted earlier: not sent again.
                post.reset_mock()
                self.use(Cursor(fetchone=[row(to_discord=True, discord_at=WHEN)]))
                _, _, body = await request("POST", "/admin/announcements/7/publish", {"post_to_discord": True}, token="t")
                self.assertEqual(body["discord"], "already_posted")
                post.assert_not_awaited()

                # Discord refused it: the claim is undone so the admin can try again.
                post.return_value = False
                cursor = Cursor(fetchone=[row(to_discord=True), (7,)])
                self.use(cursor)
                _, _, body = await request("POST", "/admin/announcements/7/publish", {"post_to_discord": True}, token="t")
                self.assertEqual(body["discord"], "failed")
                self.assertEqual(len(cursor.statements("SET discord_posted_at = NULL")), 1)

    async def test_without_a_webhook_the_admin_is_told_discord_is_not_set_up(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DISCORD_ANNOUNCE_WEBHOOK_URL", None)
            self.use(Cursor(fetchone=[row(to_discord=True)]))
            _, _, body = await request("POST", "/admin/announcements/7/publish", {"post_to_discord": True}, token="t")
        self.assertEqual(body["discord"], "not_configured")

    async def test_missing_posts_and_archive_and_delete(self):
        self.use(Cursor())
        for method, path, payload in [("PATCH", "/admin/announcements/9", {"body": "x"}), ("POST", "/admin/announcements/9/publish", {}),
                                      ("POST", "/admin/announcements/9/archive", None), ("DELETE", "/admin/announcements/9", None)]:
            status, _, _ = await request(method, path, payload, token="t")
            self.assertEqual(status, 404, path)
        cursor = Cursor(fetchone=[row(status="archived"), (7,)])
        self.use(cursor)
        _, _, body = await request("POST", "/admin/announcements/7/archive", None, token="t")
        self.assertEqual(body["announcement"]["status"], "archived")
        status, _, body = await request("DELETE", "/admin/announcements/7", None, token="t")
        self.assertEqual((status, body), (200, {"status": "deleted"}))


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    SITE, API = "https://mobians.ai/", "https://api.mobians.ai"

    def test_delivery_rules_are_the_ones_promised(self):
        claim = " ".join(announcements.CLAIM_DEVICES_SQL.split())
        for rule in ["notify_news", "COALESCE(last_news_id, 0) < %(id)s", "BETWEEN 9 AND 21", "FOR UPDATE SKIP LOCKED",
                     "SET last_news_id = %(id)s"]:
            self.assertIn(rule, claim)
        pushable = " ".join(announcements.PUSHABLE_SQL.split())
        self.assertIn("status = 'published' AND send_push AND published_at > NOW() - INTERVAL '3 days'", pushable)

    async def test_each_claimed_device_gets_the_post_once(self):
        cursor = Cursor(fetchone=[(7, "Krea 2 is here", "A new model.")], fetchall=[[("https://push.test/a", "k", "a", "tokenA1234567890x"), ("https://push.test/b", "k", "a", "tokenB1234567890x")]])
        connection = Connection(cursor)
        send = AsyncMock(side_effect=[True, RuntimeError("gone")])
        with self.assertLogs(announcements.logger, level="WARNING"):
            delivered = await announcements.deliver_news_pushes(connection, send, self.SITE, self.API)
        self.assertEqual(delivered, 1)
        self.assertEqual(cursor.statements("UPDATE push_subscriptions")[0][1], {"id": 7})
        self.assertEqual(connection.commits, 1)                       # devices are marked before anything is sent
        self.assertEqual(send.await_args_list[0].args[0], "https://push.test/a")
        self.assertEqual(send.await_args_list[0].args[3]["notification"]["title"], "Krea 2 is here")
        # Each device's Turn off button carries that device's own token.
        self.assertEqual([call.args[3]["notification"]["data"]["onActionClick"]["mute"]["url"] for call in send.await_args_list],
                         [f"{self.API}/push/mute?t=tokenA1234567890x&c=news", f"{self.API}/push/mute?t=tokenB1234567890x&c=news"])
        self.assertIn("RETURNING endpoint, p256dh, auth, mute_token", " ".join(announcements.CLAIM_DEVICES_SQL.split()))

    async def test_nothing_is_sent_when_no_post_asked_for_a_push(self):
        cursor = Cursor(fetchone=[None])
        send = AsyncMock()
        self.assertEqual(await announcements.deliver_news_pushes(Connection(cursor), send, self.SITE, self.API), 0)
        self.assertEqual(len(cursor.calls), 1)
        send.assert_not_awaited()


class EventTests(unittest.IsolatedAsyncioTestCase):
    """Counting who saw a post, clicked its button or tapped its notification."""
    BROWSER = "0f8e2a4c-1b3d-4e5f-8a9b-0c1d2e3f4a5b"

    def use(self, cursor, user=None):
        connection = Connection(cursor)
        patcher = patch.object(backend, "db_connection", connection.connection)
        patcher.start(); self.addCleanup(patcher.stop)
        backend.app.dependency_overrides[backend.get_current_user] = lambda: user
        self.addCleanup(backend.app.dependency_overrides.pop, backend.get_current_user, None)
        return connection

    async def test_a_signed_out_visitor_counts_by_their_browser_id(self):
        cursor = Cursor()
        connection = self.use(cursor)
        status, _, _ = await request("POST", "/announcements/7/events", {"kind": "view", "client_id": self.BROWSER})
        self.assertEqual(status, 204)
        sql, params = cursor.statements("INSERT INTO announcement_events")[0]
        self.assertEqual(params, ("view", f"b:{self.BROWSER}", False, 7))
        # Only published posts, and a repeat by the same person changes nothing.
        self.assertIn("WHERE id = %s AND status = 'published' ON CONFLICT DO NOTHING", sql)
        self.assertEqual(connection.commits, 1)

    async def test_a_signed_in_person_counts_by_their_account(self):
        cursor = Cursor()
        self.use(cursor, user={"user_id": ADMIN["user_id"]})
        for kind in ("link", "push_tap"):
            status, _, _ = await request("POST", "/announcements/7/events", {"kind": kind, "client_id": self.BROWSER}, token="t")
            self.assertEqual(status, 204)
        self.assertEqual([call[1] for call in cursor.calls],
                         [("link", f"u:{ADMIN['user_id']}", True, 7), ("push_tap", f"u:{ADMIN['user_id']}", True, 7)])

    async def test_unknown_events_and_nobody_to_count_are_refused(self):
        cursor = Cursor()
        self.use(cursor)
        for payload in [{"kind": "like", "client_id": self.BROWSER}, {"kind": "view"}, {"kind": "view", "client_id": "x y"},
                        {"kind": "view", "client_id": "short"}]:
            status, _, _ = await request("POST", "/announcements/7/events", payload)
            self.assertEqual(status, 400, payload)
        self.assertEqual(cursor.calls, [])

    async def test_the_admin_list_carries_counts_per_post(self):
        cursor = Cursor(fetchone=[(3,)], fetchall=[[row(post_id=8, link="/video"), row(post_id=7)],
                                                   [(8, "view", 40, 12), (8, "link", 6, 4), (8, "push_tap", 3, 1)]])
        self.use(cursor)
        backend.app.dependency_overrides[backend.require_admin] = lambda: ADMIN
        self.addCleanup(backend.app.dependency_overrides.pop, backend.require_admin, None)
        status, _, body = await request("GET", "/admin/announcements", token="t")
        self.assertEqual(status, 200)
        self.assertEqual(body["announcements"][0]["stats"], {"views": 40, "views_signed_in": 12, "link_clicks": 6, "push_taps": 3})
        self.assertEqual(body["announcements"][1]["stats"], announcements.empty_stats())
        self.assertEqual(cursor.statements("FROM announcement_events")[0][1], ([8, 7],))

    async def test_before_the_migration_the_admin_list_works_without_counts(self):
        class MissingTable(Cursor):
            async def execute(self, sql, params=None):
                if "announcement_events" in sql:
                    raise RuntimeError('relation "announcement_events" does not exist')
                await super().execute(sql, params)

        cursor = MissingTable(fetchone=[(3,)], fetchall=[[row()]])
        connection = self.use(cursor)
        backend.app.dependency_overrides[backend.require_admin] = lambda: ADMIN
        self.addCleanup(backend.app.dependency_overrides.pop, backend.require_admin, None)
        with self.assertLogs(announcements.logger, level="WARNING"):
            status, _, body = await request("GET", "/admin/announcements", token="t")
        self.assertEqual((status, body["announcements"][0]["stats"]), (200, None))
        self.assertEqual(connection.rollbacks, 1)


if __name__ == "__main__":
    unittest.main()
