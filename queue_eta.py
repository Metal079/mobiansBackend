"""How long a waiting image job still has to go: the "ETA" shown under the queue position.

The figure used to be "everyone ahead of you on the site, divided by the site's jobs per second". That is
wrong by design, because the queue is not one line: each GPU worker takes the oldest waiting job among the
models it carries. A model with a worker of its own is through in a couple of minutes while the others wait
many times longer, and the site-wide position describes neither. (Measured on 2026-11-11..13: the old figure
was within 25% of the real wait for 8% of free jobs and off by more than double for 55%.)

Which worker carries which model is not recorded in the database and changes when workers are re-routed, so
nothing here knows the routing. The estimate is read off the queue itself, for the job's own model and tier:

  by count  the model's older waiting jobs, divided by how fast that model's free jobs have been finishing;
  by wait   how long the people at the front have waited: the larger of the age of the model's oldest waiting
            job and the total wait of its most recently finished one, less the time this job has waited.

The first is the better reading for a busy model, the second for a model with few jobs (where a rate cannot be
measured) and for models that share a worker, so they are mixed by how many of the model's jobs finished in
the last ten minutes. Priority jobs barely queue: theirs is the usual submit-to-result time of the model's
recent priority jobs.

The queue position is not touched (it stays the site-wide count), and nothing here changes the order in which
jobs are served: this module only reads.
"""
from __future__ import annotations

import asyncio
import bisect
import logging
import math
import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

# ---- what the estimate is built from ----
LOOKBACK_SECONDS = 3 * 3600        # finished jobs read from the queue table
RATE_JOBS = 40                     # "how fast": the model's last 40 finished free jobs...
RATE_WINDOW_SECONDS = 3600         # ...none of them older than this
BUSY_WINDOW_SECONDS = 600          # "how busy": free jobs of the model finished in the last ten minutes
BUSY_EVEN_WEIGHT = 15              # with this many, the two readings count equally; more favours "by count"
PRIORITY_RECENT_JOBS = 15          # priority jobs of the model whose submit-to-result time is the typical one
DEFAULT_RUN_SECONDS = 15.0         # time on the GPU when the model has no priority jobs to measure it from
MIN_RUN_SECONDS = 4.0
MIN_PRIORITY_SECONDS = 3

# ---- how often the queue is read (per backend process) ----
WAITING_MAX_AGE_SECONDS = 5.0      # waiting jobs: a small indexed read
FINISHED_MAX_AGE_SECONDS = 30.0    # finished jobs: as often as the old jobs-per-second figure was refreshed
GIVE_UP_AFTER_SECONDS = 120.0      # readings older than this are not used; the caller falls back
RETRY_AFTER_FAILURE_SECONDS = 10.0
STATEMENT_TIMEOUT = "5s"

DB_NOW_SQL = "SELECT EXTRACT(EPOCH FROM now())::float8"
# Development jobs are left out of both readings: no production worker serves them.
WAITING_SQL = """
    SELECT id::text, model, COALESCE(fast_pass_enabled, FALSE), EXTRACT(EPOCH FROM create_date)::float8
    FROM generation_queue
    WHERE status = 'pending' AND is_dev_job IS NOT TRUE AND create_date IS NOT NULL
"""
# last_updated_date is a timestamp without a zone, written in the database's own time zone; for a completed
# job it is the moment the result was stored.
FINISHED_SQL = """
    SELECT model, COALESCE(fast_pass_enabled, FALSE), EXTRACT(EPOCH FROM create_date)::float8,
           EXTRACT(EPOCH FROM (last_updated_date AT TIME ZONE current_setting('TimeZone')))::float8
    FROM generation_queue
    WHERE status = 'completed' AND is_dev_job IS NOT TRUE AND create_date IS NOT NULL
      AND last_updated_date >= now() - make_interval(secs => %s)
"""


@dataclass(frozen=True)
class QueuedJob:
    job_id: str
    model: Optional[str]
    priority: bool
    created: float                 # seconds since the epoch, by the database's clock


class WaitingJobs:
    """Jobs waiting to be claimed. Rows: (job id, model, priority, created)."""

    def __init__(self, taken_at: float, rows: Iterable[tuple[Any, Any, Any, Any]]):
        self.taken_at = taken_at
        self.free: dict[str, list[tuple[float, str]]] = {}
        self.priority: dict[str, list[tuple[float, str]]] = {}
        for job_id, model, priority, created in rows:
            if created is None:
                continue
            line = (self.priority if priority else self.free).setdefault(model or "", [])
            line.append((float(created), str(job_id)))
        for line in (*self.free.values(), *self.priority.values()):
            line.sort()
        self.oldest_free: Optional[float] = min((line[0][0] for line in self.free.values()), default=None)


class FinishedJobs:
    """Jobs completed lately. Rows: (model, priority, created, finished)."""

    def __init__(self, taken_at: float, rows: Iterable[tuple[Any, Any, Any, Any]]):
        self.taken_at = taken_at
        free: dict[str, list[tuple[float, float]]] = {}
        priority: dict[str, list[tuple[float, float]]] = {}
        for model, is_priority, created, finished in rows:
            if created is None or finished is None:
                continue
            total = float(finished) - float(created)
            # A finish before its own submission, or after "now", is a bad clock reading, not a wait.
            if total < 0 or float(finished) > taken_at + 60:
                continue
            (priority if is_priority else free).setdefault(model or "", []).append((float(finished), total))
        self.free_finish_times: dict[str, list[float]] = {}
        self.last_free_total: dict[str, float] = {}
        for model, rows_ in free.items():
            rows_.sort()
            self.free_finish_times[model] = [finished for finished, _ in rows_]
            self.last_free_total[model] = rows_[-1][1]
        self.priority_totals: dict[str, list[float]] = {}
        every_priority: list[tuple[float, float]] = []
        for model, rows_ in priority.items():
            rows_.sort()
            self.priority_totals[model] = [total for _, total in rows_]
            every_priority.extend(rows_)
        every_priority.sort()
        self.every_priority_total = [total for _, total in every_priority]

    def recent_priority_totals(self, model: str) -> list[float]:
        """Submit-to-result times of the model's latest priority jobs; the site's latest when it has too few."""
        own = self.priority_totals.get(model, [])
        if len(own) >= 3:
            return own[-PRIORITY_RECENT_JOBS:]
        return self.every_priority_total[-PRIORITY_RECENT_JOBS:]

    def run_seconds(self, model: str) -> float:
        """Time on the GPU once a job is claimed: priority jobs hardly wait, so their quicker quarter shows it."""
        totals = self.priority_totals.get(model, [])
        if len(totals) < 5:
            totals = self.every_priority_total
        if len(totals) < 5:
            return DEFAULT_RUN_SECONDS
        return max(sorted(totals)[len(totals) // 4], MIN_RUN_SECONDS)


def estimate_wait_seconds(job: QueuedJob, waiting: WaitingJobs, finished: FinishedJobs, now: float) -> Optional[int]:
    """Seconds from `now` until the job's images should be ready, or None when there is nothing to go on."""
    model = job.model or ""
    age = max(now - job.created, 0.0)

    if job.priority:
        totals = finished.recent_priority_totals(model)
        if len(totals) < 3:
            return None
        return max(int(math.ceil(statistics.median(totals) - age)), MIN_PRIORITY_SECONDS)

    run = finished.run_seconds(model)
    line = waiting.free.get(model, [])
    # Older free jobs of the same model still waiting. A job submitted after the reading was taken is not in
    # it and sorts after everything that is.
    ahead = bisect.bisect_left(line, (job.created, job.job_id))
    ahead += len(waiting.priority.get(model, []))          # the model's priority jobs go first

    # By wait.
    front_created = min(line[0][0], job.created) if line else job.created
    front_age = max(now - front_created, age)
    last_total = finished.last_free_total.get(model)
    if last_total is None:
        # Nothing of this model finished lately. What still holds is that a job is served, at the latest, once
        # it is the oldest one on the site, so the oldest waiting job anywhere shows how long that takes.
        site_front_age = now - waiting.oldest_free if waiting.oldest_free is not None else 0.0
        level = max(front_age, site_front_age)
    else:
        level = max(front_age, last_total)
    by_wait = max(level - age, 0.0) + run

    # By count.
    times = finished.free_finish_times.get(model, [])
    first = max(len(times) - RATE_JOBS, bisect.bisect_left(times, now - RATE_WINDOW_SECONDS))
    measured = len(times) - first
    if measured < 3 or now <= times[first]:
        estimate = by_wait
    else:
        by_count = (ahead + 1) / (measured / (now - times[first]))
        busy = len(times) - bisect.bisect_left(times, now - BUSY_WINDOW_SECONDS)
        weight = busy / (busy + BUSY_EVEN_WEIGHT)
        estimate = weight * by_count + (1.0 - weight) * by_wait
    return max(int(math.ceil(estimate)), 1)


class QueueEta:
    """Keeps a recent reading of the queue for this process and answers from it.

    Every status check of every waiting visitor comes through here, so answering costs no query: the queue is
    read at most once per WAITING_MAX_AGE_SECONDS (waiting jobs) and FINISHED_MAX_AGE_SECONDS (finished jobs),
    by one request at a time, while the others answer from the reading already held.
    """

    def __init__(self, pool_getter: Callable[[], Any], clock: Callable[[], float] = time.monotonic):
        self._pool_getter = pool_getter
        self._clock = clock
        self._waiting: Optional[WaitingJobs] = None
        self._waiting_read_at = 0.0
        self._finished: Optional[FinishedJobs] = None
        self._finished_read_at = 0.0
        self._retry_at = 0.0
        self._lock = asyncio.Lock()

    async def estimate(self, job: QueuedJob) -> Optional[int]:
        await self._refresh()
        waiting, finished = self._waiting, self._finished
        if waiting is None or finished is None:
            return None
        clock = self._clock()
        if clock - min(self._waiting_read_at, self._finished_read_at) > GIVE_UP_AFTER_SECONDS:
            return None
        return estimate_wait_seconds(job, waiting, finished, waiting.taken_at + (clock - self._waiting_read_at))

    def _stale(self) -> tuple[bool, bool]:
        clock = self._clock()
        return (self._waiting is None or clock - self._waiting_read_at >= WAITING_MAX_AGE_SECONDS,
                self._finished is None or clock - self._finished_read_at >= FINISHED_MAX_AGE_SECONDS)

    async def _refresh(self) -> None:
        if not any(self._stale()) or self._clock() < self._retry_at:
            return
        have_reading = self._waiting is not None and self._finished is not None
        if self._lock.locked() and have_reading:
            return                                          # someone is already reading; answer from what is held
        async with self._lock:
            need_waiting, need_finished = self._stale()
            if not (need_waiting or need_finished) or self._clock() < self._retry_at:
                return
            try:
                await self._read(need_waiting, need_finished)
            except Exception as error:
                self._retry_at = self._clock() + RETRY_AFTER_FAILURE_SECONDS
                logger.warning("queue_eta_read_failed error=%s", error)

    async def _read(self, need_waiting: bool, need_finished: bool) -> None:
        pool = self._pool_getter()
        if pool is None:
            raise RuntimeError("database pool is not initialized")
        async with pool.connection() as aconn:
            async with aconn.cursor() as acur:
                await acur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                await acur.execute(DB_NOW_SQL)
                taken_at = float((await acur.fetchone())[0])
                read_at = self._clock()
                waiting_rows = finished_rows = None
                if need_waiting:
                    await acur.execute(WAITING_SQL)
                    waiting_rows = await acur.fetchall()
                if need_finished:
                    await acur.execute(FINISHED_SQL, (LOOKBACK_SECONDS,))
                    finished_rows = await acur.fetchall()
            await aconn.rollback()                          # read only: leave nothing open on the connection
        if waiting_rows is not None:
            self._waiting, self._waiting_read_at = WaitingJobs(taken_at, waiting_rows), read_at
        if finished_rows is not None:
            self._finished, self._finished_read_at = FinishedJobs(taken_at, finished_rows), read_at
