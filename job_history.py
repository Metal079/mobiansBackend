"""Copies each finished image job into generation_job_history before the queue forgets it.

generation_queue is purged after 48 hours because its rows carry the images. This task keeps one slim row
per job (migrations/064_generation_job_history.sql): who queued it, on which queue, with which model, and
how it ended. Prompts stay in `hashes`, joined by the shared job id.

Safe to run in every backend process: a transaction-level advisory lock lets one process do the work, the
copy is a single idempotent statement, and a statement timeout keeps it from holding a connection. It reads
only small columns of the queue, takes no row locks there, and never touches job ordering.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

# The time zone the database writes generation_queue.last_updated_date in (a timestamp without a zone).
QUEUE_LOCAL_TIME_ZONE = "America/Chicago"
COPY_INTERVAL_SECONDS = 30 * 60
FIRST_COPY_DELAY_SECONDS = 90
STATEMENT_TIMEOUT = "20s"
_LOCK_KEY = 6402001  # arbitrary; unique to this task

# Every finished job still in the queue is offered each time; rows already copied are left alone unless the
# job's status or refund flag has changed since (a failed job is refunded when its owner next checks on it).
COPY_SQL = f"""
    INSERT INTO generation_job_history AS history (
        job_id, queued_at, finished_at, status, job_type, model, priority,
        user_id, requester, credit_cost, refunded, batch_size, gpu_used
    )
    SELECT queue.id, queue.create_date,
           queue.last_updated_date AT TIME ZONE '{QUEUE_LOCAL_TIME_ZONE}',
           queue.status, queue.job_type, queue.model, COALESCE(queue.fast_pass_enabled, FALSE),
           queue.user_id, queue.requester, COALESCE(queue.credit_cost, 0), COALESCE(queue.refunded, FALSE),
           queue.batch_size, queue.gpu_used
    FROM generation_queue queue
    WHERE queue.status IN ('completed', 'failed')
      AND queue.create_date IS NOT NULL
      AND NOT COALESCE(queue.is_dev_job, FALSE)
    ON CONFLICT (job_id) DO UPDATE SET
        finished_at = CASE WHEN history.status IS DISTINCT FROM EXCLUDED.status
                           THEN EXCLUDED.finished_at ELSE history.finished_at END,
        status = EXCLUDED.status,
        refunded = EXCLUDED.refunded
    WHERE (history.status, history.refunded) IS DISTINCT FROM (EXCLUDED.status, EXCLUDED.refunded)
"""


async def copy_finished_jobs(pool) -> int:
    """Copy finished jobs not yet recorded. Returns rows added or corrected; -1 if another process held the lock."""
    async with pool.connection() as aconn:
        async with aconn.cursor() as acur:
            await acur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
            await acur.execute("SELECT pg_try_advisory_xact_lock(%s)", (_LOCK_KEY,))
            locked = await acur.fetchone()
            if not locked or not locked[0]:
                await aconn.rollback()
                return -1
            await acur.execute(COPY_SQL)
            changed = acur.rowcount
            await aconn.commit()
    return changed


async def job_history_task(pool_getter: Callable[[], Any]) -> None:
    await asyncio.sleep(FIRST_COPY_DELAY_SECONDS)
    while True:
        try:
            pool = pool_getter()
            if pool is not None:
                changed = await copy_finished_jobs(pool)
                if changed > 0:
                    logger.info("job_history_copied rows=%s", changed)
        except Exception as error:
            # Includes the table not existing yet; try again at the next round.
            logger.warning("job_history_copy_failed error=%s", error)
        await asyncio.sleep(COPY_INTERVAL_SECONDS)
