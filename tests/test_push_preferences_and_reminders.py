"""Per-device notification switches, the notifier's claim, and the daily-bonus reminder: fakes only."""
import os
import unittest
from datetime import date
from unittest.mock import AsyncMock, patch

import backend
import push_preferences
import push_reminders
from push_preferences import clean_preferences, clean_timezone
from test_checkout_cors import request

ENDPOINT = "https://push.test/device-1"
TOKEN = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"        # a device's mute token (migration 065)
OTHER_TOKEN = "ffeeddccbbaa99887766554433221100"
USER = "11111111-1111-4111-8111-111111111111"
TODAY = date(2026, 11, 13)


class Cursor:
    def __init__(self, fetchone=None, fetchall=None, fail_on=None):
        self.calls, self._one, self._all, self.fail_on = [], list(fetchone or []), list(fetchall or []), fail_on

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False

    async def execute(self, sql, params=None):
        self.calls.append((" ".join(sql.split()), params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("relation does not exist")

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


class CleaningTests(unittest.TestCase):
    def test_only_real_switch_values_are_kept(self):
        self.assertEqual(clean_preferences({"jobs": True, "reminders": False, "news": "yes", "other": True, "endpoint": "x"}),
                         {"jobs": True, "reminders": False})
        for nothing in [None, "jobs", 5, [], {"news": 1}]:
            self.assertEqual(clean_preferences(nothing), {})

    def test_time_zone_names_are_plain_and_bounded(self):
        for good in ["Europe/Berlin", "America/Argentina/Buenos_Aires", "Etc/GMT+5", "UTC"]:
            self.assertEqual(clean_timezone(good), good)
        self.assertEqual(clean_timezone("  Asia/Tokyo "), "Asia/Tokyo")
        for bad in [None, 5, "", "x" * 65, "Europe/Berlin'; DROP TABLE users; --", "a b"]:
            self.assertIsNone(clean_timezone(bad), bad)


class TapTests(unittest.TestCase):
    JOB = {"notification": {"title": "Your image is ready!", "body": "Done", "data": {"url": "https://mobians.ai"}}}

    def test_a_tap_on_any_notification_opens_the_site(self):
        sent = push_preferences.with_tap_action(self.JOB)
        self.assertEqual(sent["notification"]["data"], {"url": "https://mobians.ai", "onActionClick": {
            "default": {"operation": "focusLastFocusedOrOpen", "url": "https://mobians.ai"}}})
        self.assertNotIn("onActionClick", self.JOB["notification"]["data"])        # the caller's payload is not changed

    def test_notifications_that_already_say_what_a_tap_does_are_left_alone(self):
        reminder = push_reminders.build_reminder(1, "https://mobians.ai", "https://api.mobians.ai", TOKEN)
        self.assertIs(push_preferences.with_tap_action(reminder), reminder)
        for nothing_to_open in [{"notification": {"title": "x"}}, {"notification": {"title": "x", "data": {}}}, {}, None, "text"]:
            self.assertIs(push_preferences.with_tap_action(nothing_to_open), nothing_to_open)

    def test_what_is_actually_pushed_carries_the_tap_action(self):
        import asyncio, json
        with patch.object(backend, "VAPID_PRIVATE_KEY", "key"), patch.object(backend, "webpush") as webpush:
            self.assertTrue(asyncio.run(backend._send_webpush(ENDPOINT, "k", "a", self.JOB)))
        pushed = json.loads(webpush.call_args.kwargs["data"])
        self.assertEqual(pushed["notification"]["data"]["onActionClick"]["default"]["operation"], "focusLastFocusedOrOpen")


class ApplyPreferencesTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_given_switches_change_and_the_zone_must_be_one_the_database_knows(self):
        cursor = Cursor(fetchone=[(True, True, False, USER)])
        result = await push_preferences.apply_preferences(cursor, ENDPOINT, {"reminders": True}, "Europe/Berlin")
        self.assertEqual(result, {"jobs": True, "reminders": True, "news": False})
        sql, params = cursor.calls[0]
        self.assertIn("SET notify_reminders = %s, timezone = COALESCE((SELECT name FROM pg_timezone_names WHERE name = %s), timezone)", sql)
        self.assertNotIn("notify_jobs = %s", sql)
        self.assertNotIn("notify_news = %s", sql)
        self.assertEqual(params, (True, "Europe/Berlin", ENDPOINT))
        # Asking for reminders again lifts an automatic pause for that account.
        (resume_sql, resume_params), = cursor.statements("push_reminder_state")
        self.assertIn("paused_at = NULL, unanswered = 0", resume_sql)
        self.assertEqual(resume_params, (USER,))

    async def test_turning_something_off_or_just_reading_does_not_touch_the_pause(self):
        cursor = Cursor(fetchone=[(True, False, False, USER), (True, False, False, USER)])
        await push_preferences.apply_preferences(cursor, ENDPOINT, {"reminders": False}, None)
        self.assertEqual(await push_preferences.apply_preferences(cursor, ENDPOINT, {}, None),
                         {"jobs": True, "reminders": False, "news": False})
        self.assertTrue(cursor.calls[1][0].startswith("SELECT notify_jobs"))
        self.assertEqual(cursor.statements("push_reminder_state"), [])

    async def test_an_unknown_device_is_reported_as_such(self):
        self.assertIsNone(await push_preferences.apply_preferences(Cursor(), ENDPOINT, {"news": True}, None))


class PreferenceRouteTests(unittest.IsolatedAsyncioTestCase):
    def use(self, cursor):
        connection = Connection(cursor)
        patcher = patch.object(backend, "db_connection", connection.connection)
        patcher.start(); self.addCleanup(patcher.stop)
        return connection

    async def test_a_notification_button_turns_one_kind_off_for_that_device_and_nothing_else(self):
        cursor = Cursor()
        connection = self.use(cursor)
        for kind, column in [("reminders", "notify_reminders"), ("news", "notify_news")]:
            status, _, body = await request("GET", f"/push/mute?t={TOKEN}&c={kind}")
            self.assertEqual((status, body), (200, {"status": "ok"}))
            sql, params = cursor.calls[-1]
            self.assertEqual(sql, f"UPDATE push_subscriptions SET {column} = FALSE WHERE mute_token = %s")
            self.assertEqual(params, (TOKEN,))
        self.assertEqual(connection.commits, 2)
        # It cannot switch finished-job notifications off, switch anything on, or be probed: anything that is not a
        # well-formed token for one of the two kinds gets the same answer and never reaches the database.
        before = len(cursor.calls)
        for query in [f"t={TOKEN}&c=jobs", f"t={TOKEN}&c=notify_news", f"t={TOKEN}", "c=reminders", "t=short&c=news",
                      "t=" + "a" * 65 + "&c=news", "t=0f1e2d3c4b5a6978%27%20OR%201%3D1&c=news", ""]:
            status, _, body = await request("GET", "/push/mute?" + query)
            self.assertEqual((status, body), (200, {"status": "ok"}), query)
        self.assertEqual(len(cursor.calls), before)

    async def test_a_device_can_change_its_own_switches_without_signing_in(self):
        cursor = Cursor(fetchone=[(True, False, True, USER)])
        connection = self.use(cursor)
        status, _, body = await request("POST", "/push/preferences", {"endpoint": ENDPOINT, "reminders": False})
        self.assertEqual((status, body), (200, {"status": "ok", "preferences": {"jobs": True, "reminders": False, "news": True}}))
        self.assertEqual(cursor.calls[0][1], (False, ENDPOINT))
        self.assertEqual(connection.commits, 1)

    async def test_bad_requests_and_unknown_devices(self):
        self.use(Cursor())
        for body in [{}, {"endpoint": ""}, {"endpoint": 5}]:
            status, _, answer = await request("POST", "/push/preferences", body)
            self.assertEqual(status, 400, body)
        status, _, answer = await request("POST", "/push/preferences", {"endpoint": ENDPOINT, "news": True})
        self.assertEqual(status, 404)
        self.assertIn("not subscribed", answer["detail"])

    async def test_signing_out_detaches_the_device_from_the_account(self):
        cursor = Cursor()
        self.use(cursor)
        status, _, body = await request("POST", "/push/detach", {"endpoint": ENDPOINT})
        self.assertEqual((status, body), (200, {"status": "ok"}))
        sql, params = cursor.calls[0]
        self.assertIn("SET user_id = NULL, notify_reminders = FALSE WHERE endpoint = %s", sql)
        self.assertEqual(params, (ENDPOINT,))

    async def test_subscribing_stores_the_zone_and_only_the_switches_that_were_sent(self):
        cursor = Cursor(fetchone=[(True, True, False, None)])
        pool = Connection(cursor)
        with patch.object(backend, "db_pool", pool), patch.object(backend, "get_current_user", AsyncMock(return_value=None)):
            status, _, body = await request("POST", "/subscribe", {
                "userId": "browser-1", "endpoint": ENDPOINT, "expirationTime": None, "keys": {"p256dh": "k", "auth": "a"},
                "timezone": "Asia/Tokyo", "preferences": {"reminders": True, "jobs": "nope"}})
        self.assertEqual(status, 200)
        self.assertEqual(body["preferences"], {"jobs": True, "reminders": True, "news": False})
        self.assertIn("INSERT INTO push_subscriptions", cursor.calls[0][0])
        self.assertEqual(cursor.calls[1][1], (True, "Asia/Tokyo", ENDPOINT))

    async def test_a_plain_resubscribe_from_an_older_site_version_changes_no_switch(self):
        cursor = Cursor(fetchone=[(True, False, False, None)])
        with patch.object(backend, "db_pool", Connection(cursor)), patch.object(backend, "get_current_user", AsyncMock(return_value=None)):
            status, _, body = await request("POST", "/subscribe", {
                "userId": "browser-1", "endpoint": ENDPOINT, "expirationTime": None, "keys": {"p256dh": "k", "auth": "a"}})
        self.assertEqual(status, 200)
        self.assertTrue(cursor.calls[1][0].startswith("SELECT notify_jobs"))
        self.assertEqual(len(cursor.statements("UPDATE push_subscriptions")), 0)


class NotifierClaimTests(unittest.TestCase):
    def test_guest_jobs_are_claimed_only_when_their_browser_is_subscribed(self):
        import inspect
        source = " ".join(inspect.getsource(backend.job_completion_notifier_task).split())
        self.assertIn("user_id IS NOT NULL OR EXISTS ( SELECT 1 FROM push_subscriptions device "
                      "WHERE device.anonymous_id = generation_queue.requester AND device.user_id IS NULL AND device.notify_jobs)", source)
        self.assertIn("FOR UPDATE SKIP LOCKED", source)
        self.assertIn("COALESCE(refunded, FALSE), requester", source)


class ReminderTests(unittest.IsolatedAsyncioTestCase):
    SITE, API = "https://mobians.ai/", "https://api.mobians.ai"

    def candidate(self, streak=3, last_sent=None, unanswered=0, answered=False, seconds_left=14400, user=USER):
        return (user, streak, TODAY, last_sent, unanswered, answered, seconds_left)

    async def run_round(self, candidates, claims=None, devices=None, **options):
        claims = [(USER,)] * len(candidates) if claims is None else claims
        cursor = Cursor(fetchone=[(True,), *claims], fetchall=[candidates, *(devices or [[(ENDPOINT, "k", "a", TOKEN)]] * len(candidates))])
        connection = Connection(cursor)
        send = AsyncMock(return_value=True)
        counts = await push_reminders.send_due_reminders(connection, send, self.SITE, self.API, **options)
        return counts, cursor, connection, send

    def test_amounts_follow_the_bonus_rule(self):
        self.assertEqual([push_reminders.next_bonus_amount(s) for s in [0, 1, 2, 3, 40]], [30, 40, 50, 50, 50])

    def test_the_reminder_can_be_turned_off_from_the_notification_itself(self):
        note = push_reminders.build_reminder(4, self.SITE, self.API, TOKEN)["notification"]
        self.assertEqual(note["body"], "Claim +50 credits today to keep your 4-day streak going.")
        self.assertEqual(note["tag"], "daily-reminder")                 # a newer one replaces, never stacks
        self.assertEqual(note["actions"], [{"action": "mute", "title": "Turn off reminders"}])
        # What the site's service worker (Angular's) acts on: a tap brings the site forward, the button asks the
        # API to switch reminders off for this device, in the background.
        self.assertEqual(note["data"], {
            "url": "https://mobians.ai/?push=reminders", "category": "reminders",
            "onActionClick": {
                "default": {"operation": "focusLastFocusedOrOpen", "url": "https://mobians.ai/?push=reminders"},
                "mute": {"operation": "sendRequest", "url": f"https://api.mobians.ai/push/mute?t={TOKEN}&c=reminders"},
            }})

    def test_the_candidate_rules_are_the_ones_promised(self):
        sql = " ".join(push_reminders.CANDIDATES_SQL.split())
        for rule in ["u.last_daily_bonus = site.today - 1",                       # claimed yesterday, not today
                     "NOT COALESCE(u.is_banned, FALSE)", "st.paused_at IS NULL",
                     "st.last_sent_on IS DISTINCT FROM site.today",               # once a day
                     "NOW() >= site.day_start + INTERVAL '2 hours'",
                     "device.notify_reminders",
                     "COALESCE(device.timezone, 'America/Chicago')) BETWEEN 18 AND 20"]:
            self.assertIn(rule, sql)

    async def test_a_due_account_is_claimed_then_sent_to_its_devices_until_the_reset(self):
        counts, cursor, connection, send = await self.run_round(
            [self.candidate(streak=2)], devices=[[(ENDPOINT, "k", "a", TOKEN), ("https://push.test/device-2", "k", "a", OTHER_TOKEN)]])
        self.assertEqual(counts, {"due": 1, "sent": 1, "devices": 2, "paused": 0})
        (claim_sql, claim), = cursor.statements("INSERT INTO push_reminder_state")
        self.assertEqual(claim, {"user_id": USER, "today": TODAY, "unanswered": 1})
        self.assertIn("WHERE state.last_sent_on IS DISTINCT FROM EXCLUDED.last_sent_on AND state.paused_at IS NULL", claim_sql)
        self.assertEqual(connection.commits, 1)
        self.assertEqual([call.args[0] for call in send.await_args_list], [ENDPOINT, "https://push.test/device-2"])
        # Each device's Turn off button carries that device's own token.
        self.assertEqual([call.args[3]["notification"]["data"]["onActionClick"]["mute"]["url"].split("t=")[1] for call in send.await_args_list],
                         [TOKEN + "&c=reminders", OTHER_TOKEN + "&c=reminders"])
        self.assertIn("mute_token", push_reminders.DEVICES_SQL)
        self.assertEqual(send.await_args.kwargs, {"ttl": 14400})
        self.assertIn("+50 credits", send.await_args.args[3]["notification"]["body"])

    async def test_an_account_another_process_already_claimed_is_not_sent_twice(self):
        counts, _, _, send = await self.run_round([self.candidate()], claims=[None])
        self.assertEqual(counts["sent"], 0)
        send.assert_not_awaited()

    async def test_unanswered_reminders_count_up_and_an_answered_one_resets_the_count(self):
        _, cursor, _, _ = await self.run_round([self.candidate(last_sent=date(2026, 11, 10), unanswered=2, answered=False)])
        self.assertEqual(cursor.statements("INSERT INTO push_reminder_state")[0][1]["unanswered"], 3)
        _, cursor, _, _ = await self.run_round([self.candidate(last_sent=date(2026, 11, 12), unanswered=2, answered=True)])
        self.assertEqual(cursor.statements("INSERT INTO push_reminder_state")[0][1]["unanswered"], 1)

    async def test_after_three_unanswered_the_account_is_paused_instead_of_reminded(self):
        counts, cursor, _, send = await self.run_round(
            [self.candidate(last_sent=date(2026, 11, 9), unanswered=3, answered=False)], claims=[], devices=[])
        self.assertEqual(counts, {"due": 1, "sent": 0, "devices": 0, "paused": 1})
        self.assertEqual(cursor.statements("SET paused_at = NOW()")[0][1], (USER,))
        self.assertEqual(cursor.statements("INSERT INTO push_reminder_state"), [])
        send.assert_not_awaited()

    async def test_a_dry_run_counts_without_claiming_or_sending(self):
        counts, cursor, connection, send = await self.run_round([self.candidate(), self.candidate(user="u2")], only_count=True)
        self.assertEqual(counts, {"due": 2, "sent": 0, "devices": 0, "paused": 0})
        self.assertEqual(cursor.statements("push_reminder_state AS state"), [])
        self.assertEqual((connection.commits, connection.rollbacks), (0, 1))
        send.assert_not_awaited()

    async def test_nothing_happens_while_another_process_holds_the_lock(self):
        cursor = Cursor(fetchone=[(False,)])
        send = AsyncMock()
        counts = await push_reminders.send_due_reminders(Connection(cursor), send, self.SITE, self.API)
        self.assertEqual(counts["due"], 0)
        self.assertEqual(len(cursor.calls), 2)

    async def test_one_failing_device_does_not_stop_the_others(self):
        cursor = Cursor(fetchone=[(True,), (USER,)], fetchall=[[self.candidate()], [(ENDPOINT, "k", "a", TOKEN), ("https://push.test/ok", "k", "a", OTHER_TOKEN)]])
        send = AsyncMock(side_effect=[RuntimeError("gone"), True])
        with self.assertLogs(push_reminders.logger, level="WARNING"):
            counts = await push_reminders.send_due_reminders(Connection(cursor), send, self.SITE, self.API)
        self.assertEqual(counts["devices"], 1)

    async def test_the_task_is_off_by_default_and_survives_missing_tables(self):
        sleeps, rounds = [], AsyncMock(side_effect=[RuntimeError("relation does not exist"), {"due": 2, "sent": 2, "devices": 3, "paused": 0}])

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) == 4:
                raise StopAsyncIteration

        with patch.object(push_reminders.asyncio, "sleep", fake_sleep), patch.object(push_reminders, "send_due_reminders", rounds), \
             patch.dict(os.environ, {"PUSH_REMINDERS_ENABLED": "0"}), self.assertLogs(push_reminders.logger, level="INFO") as logs, \
             self.assertRaises(StopAsyncIteration):
            # Round 1: switched off. Then switched on: round 2 fails, round 3 sends.
            async def switch_on_after_first(seconds, _original=fake_sleep):
                await _original(seconds)
                if len(sleeps) == 2:
                    os.environ["PUSH_REMINDERS_ENABLED"] = "1"
            with patch.object(push_reminders.asyncio, "sleep", switch_on_after_first):
                await push_reminders.push_reminder_task(lambda: object(), AsyncMock(), self.SITE, self.API)
        self.assertEqual(sleeps, [120, 600, 600, 600])
        joined = "\n".join(logs.output)
        self.assertIn("push_reminders_off", joined)
        self.assertIn("push_reminders_failed", joined)
        self.assertIn("push_reminders due=2 sent=2 devices=3 paused=0", joined)
        self.assertEqual(rounds.await_count, 2)


if __name__ == "__main__":
    unittest.main()
