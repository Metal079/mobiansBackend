"""The wait estimate shown under the queue position (queue_eta.py): fakes only, no database."""
import asyncio
import json
import re
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import BackgroundTasks

import backend
import queue_eta
from queue_eta import FinishedJobs, QueueEta, QueuedJob, WaitingJobs, estimate_wait_seconds

NOW = 1_800_000_000.0          # any moment; every time below is relative to it
MINE, OTHER = "novaMobianXL_v20", "novaFurryXL_ilV140"


def waiting(*rows, at=NOW):
    """rows: (job id, model, priority, seconds ago it was submitted)"""
    return WaitingJobs(at, [(job_id, model, priority, at - ago) for job_id, model, priority, ago in rows])


def finished(*rows, at=NOW):
    """rows: (model, priority, seconds ago it finished, total seconds from submit to result)"""
    return FinishedJobs(at, [(model, priority, at - ago - total, at - ago) for model, priority, ago, total in rows])


def job(job_id="me", model=MINE, priority=False, ago=0.0):
    return QueuedJob(job_id, model, priority, NOW - ago)


def steady(model, every, total, count=60, priority=False):
    """`count` finished jobs of a model, one every `every` seconds up to now, each having taken `total`."""
    return [(model, priority, i * every, total) for i in range(count)]


class FreeQueueEstimateTests(unittest.TestCase):
    def test_a_model_with_its_own_short_line_is_not_charged_for_the_rest_of_the_site(self):
        # 300 older jobs of another model are waiting (the site-wide position would be 304), but only three of
        # this model, which is finishing a job every ten seconds.
        line = [(f"other-{i}", OTHER, False, 2000 - i) for i in range(300)]
        line += [("a", MINE, False, 40), ("b", MINE, False, 30), ("c", MINE, False, 20)]
        done = steady(MINE, every=10, total=45) + steady(OTHER, every=20, total=1900)
        eta = estimate_wait_seconds(job(), waiting(*line), finished(*done), NOW)
        self.assertGreaterEqual(eta, 30)
        self.assertLessEqual(eta, 60)
        # The same visitor on the crowded model is told about that model's wait instead.
        crowded = estimate_wait_seconds(job(model=OTHER), waiting(*line), finished(*done), NOW)
        self.assertGreater(crowded, 1500)

    def test_only_older_jobs_of_the_same_model_are_ahead(self):
        done = steady(MINE, every=10, total=45)
        base = [("a", MINE, False, 40), ("me", MINE, False, 10)]
        alone = estimate_wait_seconds(job(ago=10), waiting(*base), finished(*done), NOW)
        later_and_elsewhere = base + [("later", MINE, False, 5), ("x", OTHER, False, 900), ("y", OTHER, True, 3)]
        self.assertEqual(estimate_wait_seconds(job(ago=10), waiting(*later_and_elsewhere), finished(*done), NOW), alone)
        one_more_ahead = base + [("older", MINE, False, 60)]
        self.assertGreater(estimate_wait_seconds(job(ago=10), waiting(*one_more_ahead), finished(*done), NOW), alone)

    def test_the_models_waiting_priority_jobs_go_first(self):
        done = steady(MINE, every=10, total=45)
        base = [("me", MINE, False, 10)]
        without = estimate_wait_seconds(job(ago=10), waiting(*base), finished(*done), NOW)
        with_priority = estimate_wait_seconds(
            job(ago=10), waiting(*base, ("p1", MINE, True, 2), ("p2", MINE, True, 1)), finished(*done), NOW)
        self.assertGreater(with_priority, without)

    def test_a_job_submitted_after_the_reading_was_taken_is_behind_everything_in_it(self):
        done = steady(MINE, every=10, total=45)
        reading = waiting(("a", MINE, False, 40), ("b", MINE, False, 30))          # does not hold "me"
        newcomer = QueuedJob("me", MINE, False, NOW + 2)
        in_reading = waiting(("a", MINE, False, 40), ("b", MINE, False, 30), ("me", MINE, False, -2))
        self.assertEqual(estimate_wait_seconds(newcomer, reading, finished(*done), NOW + 3),
                         estimate_wait_seconds(newcomer, in_reading, finished(*done), NOW + 3))

    def test_a_quiet_model_goes_by_how_long_its_last_job_waited(self):
        # One job of this model finished 20 minutes ago after waiting 15 minutes; too few to measure a rate.
        done = [(MINE, False, 1200, 900)] + steady(OTHER, every=20, total=300)
        eta = estimate_wait_seconds(job(ago=100), waiting(("me", MINE, False, 100)), finished(*done), NOW)
        self.assertEqual(eta, 900 - 100 + int(queue_eta.DEFAULT_RUN_SECONDS))

    def test_a_longer_wait_at_the_front_of_the_line_overrides_the_last_finished_one(self):
        done = [(MINE, False, 1200, 300)]
        line = [("front", MINE, False, 800), ("me", MINE, False, 100)]
        eta = estimate_wait_seconds(job(ago=100), waiting(*line), finished(*done), NOW)
        self.assertEqual(eta, 800 - 100 + int(queue_eta.DEFAULT_RUN_SECONDS))

    def test_a_model_nobody_finished_lately_goes_by_the_oldest_job_on_the_site(self):
        line = [("old", OTHER, False, 600), ("me", "brandNewModel", False, 0)]
        eta = estimate_wait_seconds(job(model="brandNewModel"), waiting(*line), finished(*steady(OTHER, 20, 580)), NOW)
        self.assertEqual(eta, 600 + int(queue_eta.DEFAULT_RUN_SECONDS))

    def test_an_empty_site_promises_only_the_time_on_the_gpu(self):
        self.assertEqual(estimate_wait_seconds(job(), waiting(), finished(), NOW), int(queue_eta.DEFAULT_RUN_SECONDS))

    def test_the_estimate_counts_down_while_the_job_waits(self):
        done = [(MINE, False, 1200, 900)]
        reading = waiting(("me", MINE, False, 100))
        first = estimate_wait_seconds(job(ago=100), reading, finished(*done), NOW)
        a_minute_on = estimate_wait_seconds(job(ago=100), reading, finished(*done), NOW + 60)
        self.assertEqual(first - a_minute_on, 60)

    def test_a_busy_model_leans_on_the_count_and_a_quiet_one_on_the_wait(self):
        # Both models have 9 jobs ahead and a last finished job that took 1000 s. The busy one clears a job
        # every 5 s (by count: 50 s); the quiet one has finished 4 jobs in the hour (by count: about 2 hours).
        ahead = [(f"j{i}", MINE, False, 500 - i) for i in range(9)]
        busy = estimate_wait_seconds(job(), waiting(*ahead), finished(*steady(MINE, every=5, total=1000, count=200)), NOW)
        self.assertLess(busy, 250)                       # 120 of 135 parts by count (50 s), the rest by wait (~1000 s)
        quiet_done = [(MINE, False, 700 + 900 * i, 1000) for i in range(4)]
        quiet = estimate_wait_seconds(job(), waiting(*ahead), finished(*quiet_done), NOW)
        self.assertEqual(quiet, 1000 + int(queue_eta.DEFAULT_RUN_SECONDS))   # nothing finished in ten minutes: all by wait

    def test_time_on_the_gpu_comes_from_the_models_priority_jobs(self):
        done = [(MINE, True, 10 * i, 12 + i) for i in range(8)]          # priority jobs took 12..19 s
        self.assertEqual(finished(*done).run_seconds(MINE), 14)          # their quicker quarter
        self.assertEqual(finished(*done).run_seconds("unknown"), 14)     # another model borrows the site's
        self.assertEqual(finished().run_seconds(MINE), queue_eta.DEFAULT_RUN_SECONDS)

    def test_impossible_rows_are_left_out(self):
        rows = [(MINE, False, NOW - 50, NOW - 100),      # finished before it was submitted
                (MINE, False, NOW - 50, NOW + 4000),     # finished in the future (a clock or time-zone slip)
                (MINE, False, None, NOW - 5), (MINE, False, NOW - 400, None),
                (MINE, False, NOW - 400, NOW - 100)]     # the one real row: 300 s
        reading = FinishedJobs(NOW, rows)
        self.assertEqual(reading.free_finish_times[MINE], [NOW - 100])
        self.assertEqual(reading.last_free_total[MINE], 300)
        self.assertEqual(WaitingJobs(NOW, [("a", MINE, False, None), ("b", None, False, NOW - 5)]).free, {"": [(NOW - 5, "b")]})


class PriorityEstimateTests(unittest.TestCase):
    def test_priority_jobs_get_the_usual_submit_to_result_time_of_their_model(self):
        done = [(MINE, True, 30 * i, total) for i, total in enumerate([20, 22, 24, 26, 90])] + steady(OTHER, 5, 50, priority=True)
        self.assertEqual(estimate_wait_seconds(job(priority=True), waiting(), finished(*done), NOW), 24)
        self.assertEqual(estimate_wait_seconds(job(priority=True, ago=10), waiting(), finished(*done), NOW), 14)
        # A long free line does not come into it.
        line = [(f"f{i}", MINE, False, 900 - i) for i in range(200)]
        self.assertEqual(estimate_wait_seconds(job(priority=True), waiting(*line), finished(*done), NOW), 24)

    def test_a_priority_job_past_the_usual_time_shows_a_few_seconds_not_zero(self):
        done = [(MINE, True, 30 * i, 20) for i in range(5)]
        self.assertEqual(estimate_wait_seconds(job(priority=True, ago=60), waiting(), finished(*done), NOW),
                         queue_eta.MIN_PRIORITY_SECONDS)

    def test_a_model_with_too_few_priority_jobs_borrows_the_sites(self):
        done = [(MINE, True, 5, 100)] + [(OTHER, True, 30 * i, 30) for i in range(6)]
        self.assertEqual(estimate_wait_seconds(job(priority=True), waiting(), finished(*done), NOW), 30)

    def test_no_priority_history_gives_no_estimate(self):
        self.assertIsNone(estimate_wait_seconds(job(priority=True), waiting(), finished(*steady(MINE, 10, 40)), NOW))


class FakeDatabase:
    """Stands in for the connection pool: counts the reads and serves fixed rows."""

    def __init__(self, waiting_rows=(), finished_rows=(), db_now=NOW):
        self.waiting_rows, self.finished_rows, self.db_now = list(waiting_rows), list(finished_rows), db_now
        self.statements, self.rollbacks, self.fail, self.gate = [], 0, False, None
        self._last = ""

    def connection(self): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    def cursor(self): return self
    async def rollback(self): self.rollbacks += 1

    async def execute(self, sql, params=None):
        if self.fail:
            raise RuntimeError("canceling statement due to statement timeout")
        if self.gate is not None:
            await self.gate.wait()
        self._last = sql
        self.statements.append((" ".join(sql.split()), params))

    async def fetchone(self): return (self.db_now,)
    async def fetchall(self): return self.waiting_rows if "status = 'pending'" in self._last else self.finished_rows

    def reads(self, fragment): return sum(1 for sql, _ in self.statements if fragment in sql)


class QueueReadingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = 1000.0
        self.db = FakeDatabase(
            waiting_rows=[("a", MINE, False, NOW - 40)],
            finished_rows=[(MINE, False, NOW - 10 * i - 45, NOW - 10 * i) for i in range(60)])
        self.eta = QueueEta(lambda: self.db, clock=lambda: self.clock)
        self.me = QueuedJob("me", MINE, False, NOW)

    async def test_the_queue_is_read_on_a_schedule_not_per_check(self):
        first = await self.eta.estimate(self.me)
        self.assertIsNotNone(first)
        for _ in range(50):
            await self.eta.estimate(self.me)
        self.assertEqual((self.db.reads("status = 'pending'"), self.db.reads("status = 'completed'")), (1, 1))
        self.clock += queue_eta.WAITING_MAX_AGE_SECONDS
        await self.eta.estimate(self.me)
        self.assertEqual((self.db.reads("status = 'pending'"), self.db.reads("status = 'completed'")), (2, 1))
        self.clock += queue_eta.FINISHED_MAX_AGE_SECONDS
        await self.eta.estimate(self.me)
        self.assertEqual((self.db.reads("status = 'pending'"), self.db.reads("status = 'completed'")), (3, 2))
        # Reads are read-only, bounded, look back a fixed time, and leave nothing open.
        self.assertEqual(self.db.reads("SET LOCAL statement_timeout"), 3)
        self.assertEqual(self.db.rollbacks, 3)
        self.assertIn((" ".join(queue_eta.FINISHED_SQL.split()), (queue_eta.LOOKBACK_SECONDS,)), self.db.statements)
        for sql, _ in self.db.statements:
            self.assertIsNone(re.search(r"(UPDATE|INSERT|DELETE|LOCK)", sql.upper()), sql)

    async def test_time_keeps_running_between_reads_by_the_databases_clock(self):
        # The database says NOW when read; four seconds later (no new read yet) the job is four seconds older.
        late = QueueEta(lambda: FakeDatabase(finished_rows=[(MINE, False, NOW - 1000, NOW - 100)]), clock=lambda: self.clock)
        first = await late.estimate(self.me)
        self.clock += 4
        self.assertEqual(first - await late.estimate(self.me), 4)

    async def test_many_checks_at_once_cause_one_read(self):
        self.db.gate = asyncio.Event()
        checks = [asyncio.create_task(self.eta.estimate(self.me)) for _ in range(20)]
        await asyncio.sleep(0)
        self.db.gate.set()
        results = await asyncio.gather(*checks)
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(self.db.reads("status = 'pending'"), 1)

    async def test_a_failed_read_keeps_the_last_reading_then_gives_up(self):
        held = await self.eta.estimate(self.me)
        self.db.fail = True
        self.clock += queue_eta.WAITING_MAX_AGE_SECONDS
        with self.assertLogs("queue_eta", level="WARNING"):
            still = await self.eta.estimate(self.me)        # answered from the reading already held
        self.assertTrue(0 < still <= held)
        reads = len(self.db.statements)
        self.clock += 1
        await self.eta.estimate(self.me)                    # within the retry pause: no attempt
        self.assertEqual(len(self.db.statements), reads)
        self.clock += queue_eta.GIVE_UP_AFTER_SECONDS
        with self.assertLogs("queue_eta", level="WARNING"):
            self.assertIsNone(await self.eta.estimate(self.me))     # too old to answer from
        self.db.fail = False
        self.clock += queue_eta.RETRY_AFTER_FAILURE_SECONDS
        self.assertIsNotNone(await self.eta.estimate(self.me))

    async def test_no_database_gives_no_estimate(self):
        with self.assertLogs("queue_eta", level="WARNING"):
            self.assertIsNone(await QueueEta(lambda: None, clock=lambda: self.clock).estimate(self.me))


CREATED = datetime(2026, 11, 14, 8, 15, tzinfo=timezone.utc)


def pending_details(**changes):
    details = dict(id="job", status="pending", create_date=CREATED, fast_pass_enabled=False, queue_position=144,
                   job_type="txt2img", model=MINE, error_message=None, user_id=None, credit_cost=0, refunded=False,
                   last_updated_date=None)
    details.update(changes)
    return details


class BackendEtaTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_estimate_is_asked_for_the_jobs_own_model_and_tier(self):
        with patch.object(backend.queue_wait_estimates, "estimate", AsyncMock(return_value=289)) as estimate, \
             patch.object(backend, "get_jobs_per_sec", AsyncMock(return_value=0.24)) as old_rate:
            self.assertEqual(await backend.waiting_job_eta_seconds(pending_details(fast_pass_enabled=True)), 289)
        self.assertEqual(estimate.await_args.args[0], QueuedJob("job", MINE, True, CREATED.timestamp()))
        old_rate.assert_not_awaited()

    async def test_a_claimed_job_has_no_estimate(self):
        with patch.object(backend.queue_wait_estimates, "estimate", AsyncMock(return_value=5)) as estimate:
            self.assertIsNone(await backend.waiting_job_eta_seconds(pending_details(status="processing", queue_position=None)))
        estimate.assert_not_awaited()

    async def test_the_site_wide_figure_is_the_fallback(self):
        for trouble in (AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("boom"))):
            with self.subTest(trouble=trouble), patch.object(backend.queue_wait_estimates, "estimate", trouble), \
                 patch.object(backend, "get_jobs_per_sec", AsyncMock(return_value=0.24)), \
                 patch.object(backend.logger, "exception"):
                self.assertEqual(await backend.waiting_job_eta_seconds(pending_details()), 600)    # 144 / 0.24
        # Job lookups that carry no submission time (older callers, fakes) use it too.
        with patch.object(backend.queue_wait_estimates, "estimate", AsyncMock(return_value=5)) as estimate, \
             patch.object(backend, "get_jobs_per_sec", AsyncMock(return_value=0.24)):
            self.assertEqual(await backend.waiting_job_eta_seconds(pending_details(create_date=None)), 600)
        estimate.assert_not_awaited()

    async def test_the_status_check_sends_the_new_estimate_and_the_site_wide_position(self):
        with patch.object(backend, "get_generation_status_details", AsyncMock(return_value=pending_details())), \
             patch.object(backend.queue_wait_estimates, "estimate", AsyncMock(return_value=289)):
            response = await backend.get_job_status(SimpleNamespace(job_id="job"), BackgroundTasks(), None)
        self.assertEqual(json.loads(response.body), {"status": "pending", "queue_position": 144, "eta": 289})

    async def test_both_job_lookups_hand_back_what_the_estimate_needs(self):
        from contextlib import asynccontextmanager

        class Cursor:
            def __init__(self, row): self.row = row
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def execute(self, *args): pass
            async def fetchone(self): return self.row

        class Connection:
            def __init__(self, row): self.row = row
            def cursor(self): return Cursor(self.row)

        status_row = ("job", "pending", CREATED, True, "txt2img", MINE, None, None, 0, False, None)
        full_row = ("job", "pending", CREATED, True, None, "p", None, "", 1, 4, "txt2img", MINE, None, None, False,
                    None, 0, False, None, None, None)
        for lookup, row in ((backend.get_generation_status_details, status_row), (backend.get_generation_job_details, full_row)):
            @asynccontextmanager
            async def connection(*_, row=row):
                yield Connection(row)
            with self.subTest(lookup=lookup.__name__), patch.object(backend, "db_connection", connection), \
                 patch.object(backend, "get_pending_queue_position", AsyncMock(return_value=7)):
                details = await lookup("job")
            self.assertEqual((details["create_date"], details["fast_pass_enabled"], details["model"], details["queue_position"]),
                             (CREATED, True, MINE, 7))


if __name__ == "__main__":
    unittest.main()
