"""Signup source, the browser id on queued jobs, and the per-job history copy: fakes only, no database."""
import unittest
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, patch

from fastapi import BackgroundTasks

import backend
import growth_tracking
import job_history
from growth_tracking import clean_client_id, clean_signup_attribution
from test_generation_model_settings import CUSTOM_MODEL_SETTINGS

BROWSER = "0b0c9c1e-7f8e-4d7a-9a41-2f3b8f6f2c11"
NEW_USER = "22222222-2222-4222-8222-222222222222"


class Cursor:
    """Records every statement; answers fetches from a queue; can fail on a chosen statement."""

    def __init__(self, fetchone=None, fetchall=None, fail_on=None):
        self.calls, self._one, self._all, self.fail_on = [], list(fetchone or []), list(fetchall or []), fail_on
        self.rowcount = 0

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False

    async def execute(self, sql, params=None):
        self.calls.append((" ".join(sql.split()), params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError('relation "' + self.fail_on + '" does not exist')

    async def fetchone(self): return self._one.pop(0) if self._one else None
    async def fetchall(self): return self._all.pop(0) if self._all else []

    def statements(self, fragment):
        return [(sql, params) for sql, params in self.calls if fragment in sql]


class Connection:
    def __init__(self, cursor):
        self._cursor, self.commits, self.rollbacks = cursor, 0, 0

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    def cursor(self): return self._cursor
    async def commit(self): self.commits += 1
    async def rollback(self): self.rollbacks += 1


class Pool:
    def __init__(self, connection): self._connection = connection
    def connection(self): return self._connection


class CleaningTests(unittest.TestCase):
    def test_browser_ids_are_kept_and_anything_else_is_dropped(self):
        self.assertEqual(clean_client_id(BROWSER), BROWSER)
        self.assertEqual(clean_client_id("  " + BROWSER + "\n"), BROWSER)
        for bad in [None, 7, ["x"], {"a": 1}, "", "short", "x" * 65, "has space in it", "semi;colon-12345", "<script>alert(1)</script>"]:
            self.assertIsNone(clean_client_id(bad), bad)

    def test_attribution_is_trimmed_to_what_the_table_holds(self):
        cleaned = clean_signup_attribution({
            "utm_source": "  discord  ", "utm_medium": "social", "utm_campaign": "c" * 500, "utm_term": 12,
            "has_gclid": True, "referrer_host": "WWW.Reddit.com", "landing_path": "/video?utm_source=x&code=secret#top",
            "first_seen_at": "2026-11-01T10:00:00Z", "signup_cta": "wait-screen", "signup_path": "/characters/abc?x=1",
            "client_id": BROWSER, "email": "someone@example.test", "prompt": "never stored",
        })
        self.assertEqual(cleaned["utm_source"], "discord")
        self.assertEqual(len(cleaned["utm_campaign"]), 200)
        self.assertIsNone(cleaned["utm_term"])
        self.assertIs(cleaned["has_gclid"], True)
        self.assertEqual(cleaned["referrer_host"], "www.reddit.com")
        self.assertEqual(cleaned["landing_path"], "/video")            # query strings never ride along
        self.assertEqual(cleaned["signup_path"], "/characters/abc")
        self.assertEqual(cleaned["first_seen_at"], datetime(2026, 11, 1, 10, tzinfo=timezone.utc))
        self.assertEqual(cleaned["client_id"], BROWSER)
        self.assertNotIn("email", cleaned)
        self.assertNotIn("prompt", cleaned)

    def test_bad_values_are_dropped_not_refused(self):
        cleaned = clean_signup_attribution({
            "utm_source": "ok", "referrer_host": "evil.com/path?x", "landing_path": "https://evil.example/",
            "first_seen_at": "2999-01-01T00:00:00Z", "client_id": "nope", "has_gclid": "true",
        })
        self.assertEqual(cleaned["utm_source"], "ok")
        for name in ["referrer_host", "landing_path", "first_seen_at", "client_id"]:
            self.assertIsNone(cleaned[name], name)
        self.assertIs(cleaned["has_gclid"], False)
        for nothing in [None, "utm_source=x", 5, [], {}, {"unknown": "x"}, {"utm_source": "   "}]:
            self.assertIsNone(clean_signup_attribution(nothing), nothing)


class NewAccountTests(unittest.IsolatedAsyncioTestCase):
    """The real upsert_user, with the database and session creation replaced."""

    async def sign_up(self, cursor, **arguments):
        connection = Connection(cursor)
        with patch.object(backend, "db_pool", Pool(connection)), \
             patch.object(backend, "create_session_token", AsyncMock(return_value="session-token")):
            result = await backend.upsert_user(**arguments)
        return result, connection

    async def test_a_new_account_gets_one_attribution_row_after_it_is_committed(self):
        cursor = Cursor(fetchone=[None, (NEW_USER, 200), (7,)])
        result, connection = await self.sign_up(
            cursor, google_user_id="g-1", email="new@example.test", username="new@example.test",
            signup_attribution={"utm_source": "discord", "landing_path": "/video?x=1", "client_id": BROWSER,
                                "signup_cta": "wait-screen"})
        self.assertTrue(result["is_new_user"])
        self.assertEqual(result["token"], "session-token")
        order = [sql.split(" ")[0] + " " + sql.split(" ")[2] if sql.startswith("INSERT") else sql.split(" ")[0]
                 for sql, _ in cursor.calls]
        self.assertEqual(order, ["SELECT", "INSERT users", "INSERT credit_transactions", "SELECT", "INSERT user_signup_attribution"])
        (count_sql, count_params), = cursor.statements("FROM generation_queue")
        self.assertIn("requester = %s AND user_id IS NULL", count_sql)
        self.assertEqual(count_params, (BROWSER,))
        (_, row), = cursor.statements("INSERT INTO user_signup_attribution")
        self.assertEqual(row[:3], (NEW_USER, "google", "discord"))
        self.assertEqual(row[9], "/video")
        self.assertEqual(row[11:], ("wait-screen", None, BROWSER, 7))
        self.assertEqual(connection.commits, 2)             # the account, then the measurement
        self.assertEqual(len(cursor.statements("'signup_bonus'")), 1)

    async def test_a_new_account_without_any_attribution_is_still_recorded_with_its_provider(self):
        cursor = Cursor(fetchone=[None, (NEW_USER, 200)])
        result, _ = await self.sign_up(cursor, discord_user_id="d-1", username="newcomer")
        self.assertTrue(result["is_new_user"])
        (_, row), = cursor.statements("INSERT INTO user_signup_attribution")
        self.assertEqual(row[:2], (NEW_USER, "discord"))
        self.assertTrue(all(value is None or value is False for value in row[2:]))
        self.assertEqual(cursor.statements("FROM generation_queue"), [])

    async def test_a_returning_user_writes_nothing(self):
        cursor = Cursor(fetchone=[(NEW_USER, 150, None, 3, None, "g-1", "old@example.test")])
        result, connection = await self.sign_up(cursor, google_user_id="g-1",
                                                signup_attribution={"utm_source": "discord"})
        self.assertFalse(result["is_new_user"])
        self.assertEqual(cursor.statements("user_signup_attribution"), [])
        self.assertEqual(connection.commits, 1)

    async def test_a_missing_table_never_costs_the_signup(self):
        cursor = Cursor(fetchone=[None, (NEW_USER, 200)], fail_on="user_signup_attribution")
        with self.assertLogs(growth_tracking.logger, level="WARNING") as logs:
            result, connection = await self.sign_up(cursor, google_user_id="g-2",
                                                    signup_attribution={"utm_source": "x"})
        self.assertTrue(result["is_new_user"])
        self.assertEqual(result["credits"], 200)
        self.assertEqual(result["token"], "session-token")
        self.assertEqual((connection.commits, connection.rollbacks), (1, 1))
        self.assertIn("signup_attribution_not_recorded", logs.output[0])


class QueuedJobBrowserIdTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name, mock in [("get_generation_models", AsyncMock(return_value=CUSTOM_MODEL_SETTINGS)),
                           ("replace_request_image_with_original_by_hash", AsyncMock(return_value=None)),
                           ("record_attributed_job", AsyncMock(return_value=None)),
                           ("promptFilter", AsyncMock(side_effect=lambda job: (job.prompt, job.negative_prompt)))]:
            patcher = patch.object(backend, name, mock)
            patcher.start(); self.addCleanup(patcher.stop)

    async def queued_requester(self, user, **changes):
        job = backend.JobData(**(dict(model="customModel", job_type="txt2img", prompt="a blue hedgehog", width=512,
                                      height=768, seed=1, steps=20, guidance_scale=6, batch_size=4, scheduler=7,
                                      negative_prompt="blurry", queue_type="free") | changes))
        cursor = Cursor(fetchone=[("job-id",)])
        with patch.object(backend, "db_pool", Pool(Connection(cursor))):
            await backend.submit_job(job, BackgroundTasks(), user)
        (sql, params), = cursor.statements("INSERT INTO generation_queue")
        self.assertEqual(sql.count("%s"), len(params))
        # The first three columns (id, status, assigned_gpu) are filled by the statement itself.
        columns = [name.strip() for name in sql.split("(", 1)[1].split(") VALUES")[0].split(",")]
        self.assertEqual(len(columns) - 3, len(params))
        self.assertEqual(columns[columns.index("requester") - 1], "user_id")
        self.assertEqual(params[columns.index("user_id") - 3], user["user_id"] if user else None)
        return params[columns.index("requester") - 3]

    async def test_a_guest_job_carries_the_browser_id(self):
        self.assertEqual(await self.queued_requester(None, client_id=BROWSER), BROWSER)

    async def test_a_signed_in_job_carries_it_too(self):
        self.assertEqual(await self.queued_requester({"user_id": NEW_USER, "credits": 0}, client_id=BROWSER), BROWSER)

    async def test_jobs_without_a_usable_id_are_still_queued(self):
        for value in [None, "", 12345, ["x"], "not a valid id!"]:
            self.assertIsNone(await self.queued_requester(None, client_id=value), value)
        self.assertIsNone(await self.queued_requester(None))             # older site versions send nothing


class JobHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_finished_jobs_are_copied_in_one_statement_under_a_lock_with_a_time_limit(self):
        cursor = Cursor(fetchone=[(True,)])
        cursor.rowcount = 37
        connection = Connection(cursor)
        self.assertEqual(await job_history.copy_finished_jobs(Pool(connection)), 37)
        self.assertEqual([sql.split(" ")[0] for sql, _ in cursor.calls], ["SET", "SELECT", "INSERT"])
        self.assertIn("statement_timeout = '20s'", cursor.calls[0][0])
        self.assertIn("pg_try_advisory_xact_lock", cursor.calls[1][0])
        copy = cursor.calls[2][0]
        self.assertIn("INSERT INTO generation_job_history", copy)
        self.assertIn("queue.status IN ('completed', 'failed')", copy)
        self.assertIn("NOT COALESCE(queue.is_dev_job, FALSE)", copy)
        self.assertIn("AT TIME ZONE 'America/Chicago'", copy)
        self.assertIn("ON CONFLICT (job_id) DO UPDATE", copy)
        # Rows already copied are only rewritten when their status or refund flag changed.
        self.assertIn("WHERE (history.status, history.refunded) IS DISTINCT FROM (EXCLUDED.status, EXCLUDED.refunded)", copy)
        # Nothing heavy is read from the queue: no prompt, image or embedding columns.
        for heavy in ["prompt", "image", "embedding", "loras", "edit_input"]:
            self.assertNotIn(heavy, copy.lower())
        self.assertEqual(connection.commits, 1)

    async def test_nothing_is_copied_when_another_process_holds_the_lock(self):
        cursor = Cursor(fetchone=[(False,)])
        connection = Connection(cursor)
        self.assertEqual(await job_history.copy_finished_jobs(Pool(connection)), -1)
        self.assertEqual(len(cursor.calls), 2)
        self.assertEqual((connection.commits, connection.rollbacks), (0, 1))

    async def test_the_background_task_survives_a_missing_table_and_a_missing_pool(self):
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) == 4:
                raise StopAsyncIteration          # end the endless loop after three rounds

        working = Cursor(fetchone=[(True,)])
        working.rowcount = 5
        pools = iter([None, Pool(Connection(Cursor(fetchone=[(True,)], fail_on="generation_job_history"))),
                      Pool(Connection(working))])
        with patch.object(job_history.asyncio, "sleep", fake_sleep),              self.assertLogs(job_history.logger, level="INFO") as logs,              self.assertRaises(StopAsyncIteration):
            await job_history.job_history_task(lambda: next(pools))
        self.assertEqual(sleeps, [90, 1800, 1800, 1800])
        self.assertEqual(len(logs.output), 2)
        self.assertIn("job_history_copy_failed", logs.output[0])
        self.assertIn("job_history_copied rows=5", logs.output[1])


if __name__ == "__main__":
    unittest.main()
