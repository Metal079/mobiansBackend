-- Migration: Add notified_at column to generation_queue
-- Date: 2026-04-20
-- Description: Lets the backend track which completed/failed jobs have already
--              had a Web Push notification dispatched, so the notifier task
--              can poll safely without sending duplicates.

ALTER TABLE generation_queue
    ADD COLUMN IF NOT EXISTS notified_at TIMESTAMPTZ;

-- Partial index: only jobs that have finished (completed or failed) and
-- haven't been notified yet are candidates. This keeps the poller cheap
-- even as the queue table grows.
CREATE INDEX IF NOT EXISTS idx_generation_queue_pending_notify
    ON generation_queue (status, create_date)
    WHERE notified_at IS NULL AND status IN ('completed', 'failed');

COMMENT ON COLUMN generation_queue.notified_at IS
    'Timestamp when a server-initiated Web Push notification was sent to the job''s user_id. NULL means unnotified.';
