"""The credential-free 'image ready' endpoint reaches nobody; finished jobs are notified by the server instead,
to the browser that queued them."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import backend
from test_checkout_cors import request


class FakePushDatabase:
    """Stands in for push_subscriptions and honours the filters each query uses."""

    def __init__(self, subscriptions):
        self.subscriptions = subscriptions
        self.rows = []
        self.queries = []

    def connection(self, *args, **kwargs): return self
    def cursor(self): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    async def fetchall(self): return self.rows

    async def execute(self, sql, params=None):
        sql = " ".join(sql.split())
        self.queries.append(sql)
        wants_jobs = "notify_jobs" in sql
        if "anonymous_id = %s AND user_id IS NULL" in sql:
            (wanted,) = params
            matches = [s for s in self.subscriptions if s["anonymous_id"] == wanted and s["user_id"] is None]
        elif "WHERE user_id = %s AND notify_jobs AND (%s::text IS NULL OR anonymous_id = %s)" in sql:
            account, browser, same_browser = params
            assert browser == same_browser
            matches = [s for s in self.subscriptions
                       if s["user_id"] == account and (browser is None or s["anonymous_id"] == browser)]
        else:
            raise AssertionError("unexpected query: " + sql)
        if wants_jobs:
            matches = [s for s in matches if s.get("notify_jobs", True)]
        self.rows = [(s["endpoint"], "p256dh", "auth") for s in matches]


class PushAccessTests(unittest.IsolatedAsyncioTestCase):
    account = "11111111-2222-3333-4444-555555555555"

    def setUp(self):
        self.database = FakePushDatabase([
            {"user_id": self.account, "anonymous_id": "browser-of-account", "endpoint": "https://push.test/account"},
            {"user_id": self.account, "anonymous_id": "phone-of-account", "endpoint": "https://push.test/phone"},
            {"user_id": self.account, "anonymous_id": "second-device", "endpoint": "https://push.test/muted", "notify_jobs": False},
            {"user_id": "99999999-2222-3333-4444-555555555555", "anonymous_id": "browser-of-account",
             "endpoint": "https://push.test/other-account"},
            {"user_id": None, "anonymous_id": "guest-browser", "endpoint": "https://push.test/guest"},
            {"user_id": None, "anonymous_id": "guest-muted", "endpoint": "https://push.test/guest-muted", "notify_jobs": False},
        ])
        self.webpush = AsyncMock(return_value=True)
        for item in [patch.object(backend, "db_connection", self.database.connection),
                     patch.object(backend, "_send_webpush", self.webpush)]:
            item.start()
            self.addCleanup(item.stop)

    def pushed_endpoints(self):
        return [call.args[0] for call in self.webpush.await_args_list]

    async def test_the_open_endpoint_sends_nothing_for_any_id(self):
        for some_id in [self.account, "browser-of-account", "guest-browser", "anything"]:
            status, _, body = await request("GET", "/send_notification/" + some_id)
            self.assertEqual(status, 200)                       # cached site versions must not see an error
            self.assertEqual(body, {"status": "sent", "count": 0})
        self.assertEqual(self.pushed_endpoints(), [])
        self.assertEqual(self.database.queries, [])             # it does not even look anything up

    async def finished(self, account, browser, status="completed", **job):
        await backend._send_job_completion_notification(
            user_id=account, browser_id=browser, status=status,
            **{"job_type": "txt2img", "model": "m", "credit_cost": 0, "refunded": False, **job})

    async def test_a_finished_account_job_goes_only_to_the_browser_that_queued_it(self):
        # The images are only on the device that made them: the account's phone must stay quiet.
        await self.finished(self.account, "browser-of-account")
        self.assertEqual(self.pushed_endpoints(), ["https://push.test/account"])
        self.assertEqual(self.webpush.await_args.args[3]["notification"]["title"], "Your image is ready!")
        self.webpush.reset_mock()
        await self.finished(self.account, "phone-of-account", status="failed", credit_cost=15, refunded=True)
        self.assertEqual(self.pushed_endpoints(), ["https://push.test/phone"])
        self.assertEqual(self.webpush.await_args.args[3]["notification"]["title"], "Your generation failed")

    async def test_an_account_job_from_a_browser_without_notifications_reaches_no_other_device(self):
        for browser in ["computer-without-notifications", "second-device", "guest-browser"]:
            await self.finished(self.account, browser)          # not subscribed / switched off / not this account's
        self.assertEqual(self.pushed_endpoints(), [])

    async def test_an_account_job_without_a_browser_id_goes_to_all_the_accounts_devices_as_before(self):
        for unknown in [None, ""]:                               # e.g. an AI edit from a site version that sent none
            await self.finished(self.account, unknown)
        self.assertEqual(self.pushed_endpoints(), ["https://push.test/account", "https://push.test/phone"] * 2)

    async def test_videos_and_loras_still_reach_every_device_of_the_account(self):
        # They are listed from the server, so every device can show them (video_completion_notifier_task, LoRA ready).
        self.assertEqual(await backend.send_push_to_user(self.account, {"notification": {"title": "Your video is ready!"}}), 2)
        self.assertEqual(self.pushed_endpoints(), ["https://push.test/account", "https://push.test/phone"])

    async def test_a_finished_guest_job_goes_to_the_browser_that_queued_it(self):
        await self.finished(None, "guest-browser")
        self.assertEqual(self.pushed_endpoints(), ["https://push.test/guest"])

    async def test_a_browser_id_never_reaches_a_signed_in_device_or_a_muted_one(self):
        for browser in ["browser-of-account", "guest-muted", "no-such-browser"]:
            await self.finished(None, browser)
        self.assertEqual(self.pushed_endpoints(), [])

    async def test_a_job_with_neither_account_nor_browser_id_notifies_nobody(self):
        await self.finished(None, None, status="failed", credit_cost=15, refunded=True)
        self.assertEqual(self.pushed_endpoints(), [])
        self.assertEqual(self.database.queries, [])


class NotifierRoundTests(unittest.IsolatedAsyncioTestCase):
    """One round of the real notifier: what it claimed is announced with the browser id of each job."""

    class Claimed:
        def __init__(self, rows): self.rows, self.commits = rows, 0
        def connection(self): return self
        def cursor(self): return self
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return False
        async def execute(self, sql, params=None): pass
        async def fetchall(self): return self.rows
        async def commit(self): self.commits += 1

    async def test_each_claimed_job_is_announced_to_the_browser_that_queued_it(self):
        account = PushAccessTests.account
        pool = self.Claimed([
            (account, "completed", "txt2img", "m", 0, False, "computer"),      # signed in: its own browser, not the whole account
            (None, "completed", "txt2img", "m", 0, False, "guest-browser"),
            (account, "failed", "instruction_edit", "m", 20, True, None),       # no browser id recorded
        ])
        announce = AsyncMock()
        stop_after_one_round = AsyncMock(side_effect=[None, asyncio.CancelledError()])
        with patch.object(backend, "db_pool", pool), patch.object(backend, "_send_job_completion_notification", announce), \
                patch.object(backend.asyncio, "sleep", stop_after_one_round):
            with self.assertRaises(asyncio.CancelledError):
                await backend.job_completion_notifier_task()
        self.assertEqual(pool.commits, 1)
        self.assertEqual([(call.kwargs["user_id"], call.kwargs["browser_id"], call.kwargs["status"]) for call in announce.await_args_list],
                         [(account, "computer", "completed"), (None, "guest-browser", "completed"), (account, None, "failed")])


if __name__ == "__main__":
    unittest.main()
